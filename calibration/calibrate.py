"""Fit drag coefficient Cd and restitution e so the sim reproduces tracked ball trajectories.

What is fitted: Cd and e (shared by all clips), plus each clip's start position and velocity
(x0, y0, vx0, vy0). The start state is unknown too: we only see the ball once it's moving, and
a small error there would otherwise get blamed on Cd/e.

Loss: mean squared distance between the sim and the tracked positions at each video frame time.
The sim steps every 1 ms; a 240 fps frame lands between two steps, so the sim position there is
linearly interpolated.

Two optimizers, same loss:
  1. Warp autodiff + Adam. Every clip runs as one env of a batched sim; each step's state is kept
     in its own row of a 2D array so wp.Tape can run the whole simulation backwards and give the
     exact gradient of the loss w.r.t. every parameter in one backward pass.
  2. scipy.optimize.least_squares (trust-region Gauss-Newton) on the same residuals, with the
     Jacobian from finite differences: one extra forward sim per parameter per iteration.

"Before" vs "after": a fair "before" uses the uncalibrated Cd/e from config.py but still fits each
clip's start state (the best that sim can do). "After" fits everything. So the RMSE reduction
measures what calibrating Cd and e buys, not what fixing the start state buys.

Run from the repo root:
  python -m calibration.calibrate                          # synthetic clip, compares to the known truth
  python -m calibration.calibrate results/phase3_tracking/tracks/a.csv ... # your tracked clips
Outputs: results/phase4_calibration/calibration.json, results/phase4_calibration/calibration.png
"""
import argparse
import json
import math
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import warp as wp
from scipy.optimize import least_squares

import config as cfg
from sim.physics import step_kernel


@wp.kernel
def loss_kernel(X: wp.array2d(dtype=wp.vec2),  # ball positions [step, env]
                env: wp.array(dtype=int), step: wp.array(dtype=int), alpha: wp.array(dtype=float),
                meas: wp.array(dtype=wp.vec2), inv_m: float, loss: wp.array(dtype=float)):
    """One thread per measurement: interpolate the sim between two steps, add squared error."""
    k = wp.tid()
    s = step[k]
    i = env[k]
    pred = (1.0 - alpha[k]) * X[s, i] + alpha[k] * X[s + 1, i]
    d = pred - meas[k]
    wp.atomic_add(loss, 0, wp.dot(d, d) * inv_m)


class TrajectorySim:
    """All clips as parallel envs, every step stored, so the whole run is differentiable."""

    def __init__(self, tracks, device=None):
        self.device = wp.get_device(device)
        self.n = len(tracks)
        self.T = int(math.ceil(max(tr[-1, 0] for tr in tracks) / cfg.DT)) + 1
        shape = (self.T + 1, self.n)
        kw = dict(device=self.device, requires_grad=True)
        self.X = wp.zeros(shape, dtype=wp.vec2, **kw)   # ball position
        self.V = wp.zeros(shape, dtype=wp.vec2, **kw)   # ball velocity
        self.P = wp.zeros(shape, dtype=wp.vec2, **kw)   # paddle position (parked out of the way)
        self.A = wp.zeros(shape, dtype=float, **kw)     # paddle angle
        self.P[0].assign(np.tile([cfg.PADDLE_X_MAX, cfg.PADDLE_Y_MAX], (self.n, 1)))
        self.cmd = wp.zeros(self.n, dtype=wp.vec3, device=self.device)
        self.hits = wp.zeros(self.n, dtype=int, device=self.device)
        self.cd = wp.zeros(1, dtype=float, **kw)
        self.e = wp.zeros(1, dtype=float, **kw)
        self.loss = wp.zeros(1, dtype=float, **kw)
        # Row views per step, built once (the kernel takes 1D arrays).
        self.rows = [(self.X[t], self.V[t], self.P[t], self.A[t]) for t in range(self.T + 1)]

        # Flatten all measurements: which env, which step it falls after, and how far in.
        env = np.concatenate([np.full(len(tr), i) for i, tr in enumerate(tracks)])
        t = np.concatenate([tr[:, 0] for tr in tracks]) / cfg.DT
        step = np.floor(t).astype(int)
        self.meas_np = np.concatenate([tr[:, 1:3] for tr in tracks])
        self.env_np, self.step_np, self.alpha_np = env, step, t - step
        dev = self.device
        self.m_env = wp.array(env, dtype=int, device=dev)
        self.m_step = wp.array(step, dtype=int, device=dev)
        self.m_alpha = wp.array(self.alpha_np, dtype=float, device=dev)
        self.m_xy = wp.array(self.meas_np, dtype=wp.vec2, device=dev)

    def set_params(self, theta):
        """theta = [Cd, e, then x0, y0, vx0, vy0 for each clip]."""
        self.cd.assign([theta[0]])
        self.e.assign([theta[1]])
        s = np.asarray(theta[2:]).reshape(self.n, 4)
        self.X[0].assign(s[:, :2])
        self.V[0].assign(s[:, 2:])

    def forward(self):
        for t in range(self.T):
            wp.launch(step_kernel, dim=self.n, device=self.device,
                      inputs=[*self.rows[t], self.cmd, self.cd, self.e],
                      outputs=[*self.rows[t + 1], self.hits])
        self.loss.zero_()
        wp.launch(loss_kernel, dim=len(self.meas_np), device=self.device,
                  inputs=[self.X, self.m_env, self.m_step, self.m_alpha, self.m_xy,
                          1.0 / len(self.meas_np)],
                  outputs=[self.loss])

    def loss_and_grad(self, theta):
        """Loss and d(loss)/d(theta) from one forward + one backward (reverse-mode) pass."""
        self.set_params(theta)
        if self.device.is_cuda:
            # Record the ~2 x T kernel launches into a CUDA graph once, then replay it: removes
            # the Python + per-launch overhead that otherwise dominates (T is ~1600 launches).
            if not hasattr(self, "graph"):
                self.tape = wp.Tape()
                with wp.ScopedCapture(device=self.device) as cap:
                    with self.tape:
                        self.forward()
                    self.tape.backward(self.loss)
                self.graph = cap.graph
            self.tape.zero()  # gradients accumulate, so clear them before each replay
            wp.capture_launch(self.graph)
            tape = self.tape
        else:
            tape = wp.Tape()
            with tape:
                self.forward()
            tape.backward(self.loss)
        # The start state is row 0 of X and V, so its gradient lands in row 0 of their .grad.
        g = np.concatenate([self.cd.grad.numpy(), self.e.grad.numpy(),
                            np.hstack([self.X.grad.numpy()[0], self.V.grad.numpy()[0]]).ravel()])
        loss = self.loss.numpy()[0]
        if not self.device.is_cuda:
            tape.zero()
        return loss, g

    def residuals(self, theta):
        """Sim minus measured position at every frame, flattened (what least_squares wants)."""
        self.set_params(theta)
        self.forward()
        X = self.X.numpy()
        a = self.alpha_np[:, None]
        pred = (1 - a) * X[self.step_np, self.env_np] + a * X[self.step_np + 1, self.env_np]
        return (pred - self.meas_np).ravel()

    def rmse(self, theta):
        return float(np.sqrt(np.mean(self.residuals(theta).reshape(-1, 2) ** 2) * 2))


def adam(sim, theta, iters, lr=cfg.CALIB_LR):
    """Gradient descent with Adam.

    Adam scales each parameter's step by a running estimate of its gradient size, so Cd, e,
    positions (m) and velocities (m/s) all move at a sensible rate without hand-tuned scaling.
    The learning rate decays exponentially: big steps first, then fine convergence.
    """
    theta = np.array(theta, dtype=float)
    m, v, hist = np.zeros_like(theta), np.zeros_like(theta), []
    best = (np.inf, theta.copy())
    b1, b2 = 0.9, 0.999
    for k in range(1, iters + 1):
        loss, g = sim.loss_and_grad(theta)
        hist.append(loss)
        if loss < best[0]:
            best = (loss, theta.copy())  # early large steps can overshoot; keep the best seen
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        step = lr[0] * (lr[1] / lr[0]) ** (k / iters)
        theta -= step * (m / (1 - b1**k)) / (np.sqrt(v / (1 - b2**k)) + 1e-12)
        theta[0] = max(theta[0], 0.0)              # Cd >= 0
        theta[1] = min(max(theta[1], 0.0), 1.0)    # 0 <= e <= 1
    return best[1], hist


def start_state_guess(tr, n=cfg.CALIB_INIT_SAMPLES):
    """Start position/velocity from a quadratic fit to the first n samples (before any bounce)."""
    t = tr[:n, 0]
    px, py = np.polyfit(t, tr[:n, 1], 2), np.polyfit(t, tr[:n, 2], 2)
    return [px[2], py[2], px[1], py[1]]  # value and slope at t = 0


def gravity_check(tr):
    """Sanity check on fps and scale: a parabola fit to y(t) before the first bounce should give
    roughly g = 9.8 m/s^2 (a bit off because of drag). If it's far off, fix --fps or the clicks
    in tracking first, or the error will be absorbed into a wrong Cd."""
    b = bounces(tr)
    end = b[0] if len(b) else len(tr)
    return -2 * np.polyfit(tr[:end, 0], tr[:end, 2], 2)[0]


def bounces(tr, w=10):
    """Indices of bounces: samples that are the lowest point within +-w frames.
    (A plain 'velocity flips sign' test also fires on tracking noise at the top of each arc.)"""
    y = tr[:, 2]
    return [i for i in range(w, len(y) - w) if y[i] == y[i - w:i + w + 1].min()]


def ground_check(tr):
    """Lowest tracked height at each bounce. Should be ~BALL_RADIUS (0.037 m): the sim bounces
    when the center is one radius up. A different value means y = 0 (your first click) is off,
    and that error would be absorbed into a wrong e."""
    return tr[bounces(tr), 2]


def load_tracks(paths):
    tracks = []
    for p in paths:
        tr = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
        tr[:, 0] -= tr[0, 0]  # each clip's clock starts at its first detection
        tracks.append(tr)
    # shortcut: assumes every row is free flight + bounces; trim hand-held frames out of real
    # CSVs first (delete rows), or add a --t-start/--t-end per clip if that gets tedious.
    return tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracks", nargs="*", help="track CSVs (default: the synthetic clip)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    synthetic = not args.tracks
    paths = args.tracks or ["results/phase3_tracking/tracks/synthetic.csv"]

    wp.config.quiet = True
    wp.init()
    tracks = load_tracks(paths)
    for p, tr in zip(paths, tracks):
        print(f"{p}: {len(tr)} samples over {tr[-1, 0]:.2f} s | gravity check g = "
              f"{gravity_check(tr):.2f} m/s^2 (expect 9.3-10.3: 9.8 shifted a few % by drag) | "
              f"bounce heights {np.round(ground_check(tr), 3)} m (expect {cfg.BALL_RADIUS}-0.05: "
              f"frames rarely catch the exact contact)")

    sim = TrajectorySim(tracks, args.device)
    guess = np.array([cfg.DRAG_CD_INIT, cfg.RESTITUTION_INIT]
                     + [s for tr in tracks for s in start_state_guess(tr)])
    # diff_step 1e-3 (for least_squares' finite differences): the sim runs in float32, so steps
    # must be big enough that the change in output isn't drowned out by rounding noise.
    ls_kw = dict(diff_step=1e-3, x_scale="jac")

    # "Before": uncalibrated Cd/e, with each clip's start state fitted as well as possible
    # (least squares on just those 4 numbers per clip). This is the strongest uncalibrated
    # baseline, so the reduction below isn't inflated by a sloppy start.
    def residuals_states(s):
        return sim.residuals(np.r_[guess[:2], s])
    theta_before = np.r_[guess[:2], least_squares(residuals_states, guess[2:], **ls_kw).x]

    # Method 1: Warp autodiff + Adam on Cd, e and the start states together.
    t0 = time.perf_counter()
    theta_gd, hist_gd = adam(sim, theta_before, cfg.CALIB_ITERS)
    t_gd = time.perf_counter() - t0

    # Method 2: scipy least squares on everything, from the same start.
    t0 = time.perf_counter()
    lo = np.r_[0.0, 0.0, np.full(4 * len(tracks), -np.inf)]
    hi = np.r_[2.0, 1.0, np.full(4 * len(tracks), np.inf)]
    ls = least_squares(sim.residuals, theta_before, bounds=(lo, hi), **ls_kw)
    t_ls = time.perf_counter() - t0

    rmse_before, rmse_gd, rmse_ls = sim.rmse(theta_before), sim.rmse(theta_gd), sim.rmse(ls.x)
    result = {
        "drag_cd": float(theta_gd[0]), "restitution": float(theta_gd[1]),
        "uncalibrated": {"drag_cd": cfg.DRAG_CD_INIT, "restitution": cfg.RESTITUTION_INIT},
        "scipy": {"drag_cd": float(ls.x[0]), "restitution": float(ls.x[1])},
        "rmse_mm": {"before": 1000 * rmse_before, "after_warp_adam": 1000 * rmse_gd,
                    "after_scipy": 1000 * rmse_ls},
        "rmse_reduction_pct": 100 * (1 - rmse_gd / rmse_before),
        "time_s": {"warp_adam": t_gd, "scipy_least_squares": t_ls},
        "sim_runs": {"warp_adam": f"{cfg.CALIB_ITERS} forward+backward",
                     "scipy": f"{ls.nfev} forward + {ls.njev} Jacobians x {len(guess)} forward"},
        "data": paths, "synthetic": synthetic,
    }
    if synthetic:  # the "reality" model behind the clip, including effects the sim can't represent
        result["reality_model"] = {
            "drag_cd": cfg.SYNTH_TRUE_CD,
            "restitution": f"{cfg.SYNTH_E0} - {cfg.SYNTH_E_SLOPE} * impact speed",
            "lift_cl": cfg.SYNTH_LIFT_CL, "bounce_vx_keep": cfg.SYNTH_BOUNCE_VX_KEEP,
            "perspective_scale": cfg.SYNTH_PERSPECTIVE}

    os.makedirs("results/phase4_calibration", exist_ok=True)
    with open("results/phase4_calibration/calibration.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    plot(sim, tracks, theta_before, theta_gd, hist_gd)


def plot(sim, tracks, theta_before, theta_gd, hist_gd):
    t_sim = np.arange(sim.T + 1) * cfg.DT
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    for theta, style, label in [(theta_before, "--", f"sim, uncalibrated (Cd={theta_before[0]:.2f}, e={theta_before[1]:.2f})"),
                                (theta_gd, "-", f"sim, calibrated (Cd={theta_gd[0]:.3f}, e={theta_gd[1]:.3f})")]:
        sim.set_params(theta)
        sim.forward()
        X = sim.X.numpy()
        for i, tr in enumerate(tracks):
            keep = t_sim <= tr[-1, 0]
            a.plot(t_sim[keep], X[keep, i, 1], style, lw=1.5, label=label if i == 0 else None)
    for i, tr in enumerate(tracks):
        a.plot(tr[:, 0], tr[:, 2], "k.", ms=2, label="tracked" if i == 0 else None)
    a.set_xlabel("t (s)"); a.set_ylabel("height y (m)"); a.legend(fontsize=8)
    a.set_title("sim vs tracked trajectory")
    b.semilogy(np.sqrt(hist_gd) * 1000)
    b.set_xlabel("Adam iteration"); b.set_ylabel("RMSE (mm)")
    b.set_title("Warp autodiff gradient descent (Cd, e, start states)")
    fig.tight_layout()
    fig.savefig("results/phase4_calibration/calibration.png", dpi=120)
    print("saved results/phase4_calibration/calibration.json and results/phase4_calibration/calibration.png")


if __name__ == "__main__":
    main()
