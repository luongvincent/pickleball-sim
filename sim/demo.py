"""Phase 1 demo: N parallel serves in Warp, a scripted paddle, and an animation of env 0.

Run from the repo root:  python -m sim.demo [--n 1024] [--device cuda:0] [--show]
The paddle controller here is a hand-written P-controller, just to show contacts work.
The learned agent comes in Phase 5.
"""
import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import warp as wp
from matplotlib.animation import FuncAnimation, PillowWriter

import config as cfg
from sim.physics import BatchSim, sample_serves


def scripted_cmd(ball_x, pad_x, pad_angle):
    """Track the ball's height, hold x, tilt the face up ~20 deg so returns go up and over."""
    cmd = np.zeros((len(ball_x), 3), dtype=np.float32)
    cmd[:, 1] = 12.0 * (ball_x[:, 1] - pad_x[:, 1])        # vy: follow the ball's height
    cmd[:, 2] = 10.0 * ((np.pi - 0.35) - pad_angle)        # omega: hold the tilt
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--device", default=None, help="cuda:0 or cpu (default: Warp's preferred)")
    ap.add_argument("--seconds", type=float, default=2.5)
    ap.add_argument("--show", action="store_true", help="also open an interactive window")
    args = ap.parse_args()

    wp.init()
    sim = BatchSim(args.n, device=args.device)
    rng = np.random.default_rng(0)
    sim.reset(*sample_serves(args.n, rng))

    n_steps = int(args.seconds / (cfg.DT * cfg.SUBSTEPS))
    hist = {"ball": [], "pad": [], "ang": []}
    sim.step(np.zeros((args.n, 3)))  # first launch compiles the kernel; keep it out of the timing
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        bx, px, pa = sim.ball_x(), sim.pad_x(), sim.pad_angle()
        hist["ball"].append(bx[0]); hist["pad"].append(px[0]); hist["ang"].append(pa[0])
        sim.step(scripted_cmd(bx, px, pa))
    wp.synchronize()
    elapsed = time.perf_counter() - t0

    phys_steps = n_steps * cfg.SUBSTEPS * args.n
    hits = sim.hits.numpy()
    print(f"device={sim.device}  envs={args.n}  physics env-steps/s={phys_steps / elapsed:,.0f}"
          f"  (includes a GPU->CPU copy every control step for the scripted controller)")
    print(f"envs where the paddle touched the ball: {np.mean(hits > 0):.0%}")

    animate(np.array(hist["ball"]), np.array(hist["pad"]), np.array(hist["ang"]), args.show)


def animate(ball, pad, ang, show):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    L, nx, nh = cfg.COURT_LENGTH, cfg.NET_X, cfg.NET_HEIGHT
    ax.plot([0, L], [0, 0], "k-", lw=2)                       # court surface
    ax.plot([nx, nx], [0, nh], color="gray", lw=3)            # net
    for kx in (nx - cfg.KITCHEN, nx + cfg.KITCHEN):            # kitchen lines
        ax.axvline(kx, color="lightgray", ls="--", lw=1)
    ax.set_xlim(-0.5, L + 1.0); ax.set_ylim(0, 3.0); ax.set_aspect("equal")
    ax.set_xlabel("x along court (m)"); ax.set_ylabel("height (m)")
    trail, = ax.plot([], [], "y-", lw=1, alpha=0.6)
    ball_dot = plt.Circle((0, 0), cfg.BALL_RADIUS * 2, color="gold", ec="k")  # drawn 2x for visibility
    ax.add_patch(ball_dot)
    paddle, = ax.plot([], [], "b-", lw=4)
    title = ax.set_title("")

    def frame(k):
        trail.set_data(ball[:k + 1, 0], ball[:k + 1, 1])
        ball_dot.center = ball[k]
        t = np.array([-np.sin(ang[k]), np.cos(ang[k])]) * cfg.PADDLE_HALF_LENGTH  # face direction
        paddle.set_data([pad[k, 0] - t[0], pad[k, 0] + t[0]], [pad[k, 1] - t[1], pad[k, 1] + t[1]])
        title.set_text(f"env 0   t = {k * cfg.DT * cfg.SUBSTEPS:.2f} s")
        return trail, ball_dot, paddle, title

    frames = range(0, len(ball), 2)  # every other control step -> 50 fps GIF
    anim = FuncAnimation(fig, frame, frames=frames, blit=False)
    os.makedirs("results/phase1_physics", exist_ok=True)
    anim.save("results/phase1_physics/demo.gif", writer=PillowWriter(fps=50))
    print("saved results/phase1_physics/demo.gif")
    if show:
        plt.show()


if __name__ == "__main__":
    main()
