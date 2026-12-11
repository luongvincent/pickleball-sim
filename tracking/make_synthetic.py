"""Render a synthetic slow-mo video of a yellow ball, so the tracker can be tested before filming.

The ball's motion comes from a small numpy "reality" model, NOT our Warp sim. It has effects the
sim deliberately lacks, so calibration faces a real sim-to-real gap:
  - Magnus lift from backspin (sim: no spin)
  - restitution that drops with impact speed (sim: one constant e)
  - friction at the bounce that slows the ball horizontally (sim: no friction)
  - perspective: the ball flies a bit nearer the camera than the stick, so it looks ~2% bigger
    and faster than it is (tracker: assumes one scale)
Drag is the same quadratic law with Cd = SYNTH_TRUE_CD.

The scene mimics what you'll film: fixed camera, side view, a 1 m stick lying on the court,
pixel noise, and lossy mp4 compression.

Run from the repo root:  python -m tracking.make_synthetic
Outputs: results/phase3_tracking/synthetic.mp4 and results/phase3_tracking/synthetic_truth.csv (t, x, y in meters, true positions).
"""
import os

import cv2
import numpy as np

import config as cfg


def simulate_reality(dt=1e-4):
    """True ball trajectory at every video frame, as an (n_frames, 3) array of t, x, y."""
    K = 0.5 * cfg.AIR_DENSITY * cfg.BALL_AREA / cfg.BALL_MASS
    r = cfg.BALL_RADIUS
    x, v = np.array(cfg.SYNTH_X0, float), np.array(cfg.SYNTH_V0, float)
    xs = [x.copy()]
    for _ in range(int(cfg.SYNTH_DURATION / dt) + 1):
        speed = np.linalg.norm(v)
        a = (np.array([0.0, -cfg.GRAVITY])
             - cfg.SYNTH_TRUE_CD * K * speed * v                          # drag, against v
             + cfg.SYNTH_LIFT_CL * K * speed * np.array([-v[1], v[0]]))   # lift, v turned +90 deg
        v_new = v + a * dt
        x = x + 0.5 * (v + v_new) * dt
        v = v_new
        if x[1] < r and v[1] < 0:  # bounce, mirrored like the sim but with the extra effects
            e = cfg.SYNTH_E0 - cfg.SYNTH_E_SLOPE * abs(v[1])
            x[1] = r + e * (r - x[1])
            v = np.array([cfg.SYNTH_BOUNCE_VX_KEEP * v[0], -e * v[1]])
        xs.append(x.copy())
    xs = np.array(xs)
    t_phys = np.arange(len(xs)) * dt
    t = np.arange(int(cfg.SYNTH_DURATION * cfg.SYNTH_FPS)) / cfg.SYNTH_FPS
    return np.stack([t, np.interp(t, t_phys, xs[:, 0]), np.interp(t, t_phys, xs[:, 1])], axis=1)


def world_to_px(x, y, perspective=1.0):
    """World meters -> pixel (u right, v down). perspective > 1 draws a point as if it were nearer
    the camera than the stick: magnified about the image center."""
    ox, oy = cfg.SYNTH_ORIGIN_PX
    u, v = ox + x * cfg.SYNTH_PX_PER_M, oy - y * cfg.SYNTH_PX_PER_M
    cu, cv = cfg.SYNTH_SIZE[0] / 2, cfg.SYNTH_SIZE[1] / 2
    return cu + (u - cu) * perspective, cv + (v - cv) * perspective


def stick_clicks():
    """Pixel coords of the stick's two ends: what you'd click in tracking/track.py."""
    return [world_to_px(0.0, 0.0), world_to_px(1.0, 0.0)]


def render(truth, path, perspective, seed=0):
    w, h = cfg.SYNTH_SIZE
    rng = np.random.default_rng(seed)
    # Static background: blue court, lighter floor, white 1 m stick with 10 cm ticks.
    bg = np.full((h, w, 3), (120, 80, 40), np.uint8)  # BGR
    floor_v = int(round(world_to_px(0, 0)[1]))
    bg[floor_v:] = (150, 110, 70)
    (u0, v0), (u1, _) = stick_clicks()
    cv2.rectangle(bg, (int(u0), int(v0)), (int(u1), int(v0) + 6), (240, 240, 240), -1)
    for k in range(11):
        u = int(u0 + k * (u1 - u0) / 10)
        cv2.line(bg, (u, int(v0)), (u, int(v0) + 6), (0, 0, 0), 1)

    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), cfg.SYNTH_FPS, (w, h))
    r_px = cfg.BALL_RADIUS * cfg.SYNTH_PX_PER_M * perspective
    shift = 4  # draw with 1/16-pixel precision so the ball center isn't snapped to whole pixels
    for _, x, y in truth:
        frame = bg.copy()
        u, v = world_to_px(x, y, perspective)
        cv2.circle(frame, (int(round(u * 2**shift)), int(round(v * 2**shift))),
                   int(round(r_px * 2**shift)), (40, 235, 215), -1, cv2.LINE_AA, shift)  # yellow-green
        noise = rng.normal(0, 4, frame.shape)  # sensor noise
        out.write(np.clip(frame + noise, 0, 255).astype(np.uint8))
    out.release()


def make(video_path="results/phase3_tracking/synthetic.mp4", truth_path="results/phase3_tracking/synthetic_truth.csv",
         perspective=cfg.SYNTH_PERSPECTIVE):
    os.makedirs(os.path.dirname(video_path) or ".", exist_ok=True)
    truth = simulate_reality()
    render(truth, video_path, perspective)
    np.savetxt(truth_path, truth, delimiter=",", header="t,x,y", comments="", fmt="%.6f")
    return truth


if __name__ == "__main__":
    make()
    clicks = stick_clicks()
    print("saved results/phase3_tracking/synthetic.mp4 and results/phase3_tracking/synthetic_truth.csv")
    print(f"stick ends in pixels (for --clicks): {clicks[0][0]:.0f},{clicks[0][1]:.0f},"
          f"{clicks[1][0]:.0f},{clicks[1][1]:.0f}")
