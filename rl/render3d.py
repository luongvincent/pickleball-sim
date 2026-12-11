"""3D video of trained policies returning serves: python -m rl.render3d -> results/videos/pickleball_3d.mp4 (+ .gif preview)

Both policies play the same serves on the calibrated sim: first the one trained on calibrated
physics, then the one trained on uncalibrated physics. The sim is 2D (side view), so the ball
and paddle move in the plane of the court's center line.
"""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from stable_baselines3 import PPO

import config as cfg
from rl.env import ServeReturnEnv
from rl.train import model_path

L, W, MID = cfg.COURT_LENGTH, cfg.COURT_WIDTH, cfg.COURT_WIDTH / 2
STRIDE = round(cfg.RENDER_SLOWMO / cfg.RENDER_FPS / cfg.DT)  # 1 ms sim steps per video frame
TRAIL = 40                                                   # frames of ball trail
LABELS = {"in": "IN: return lands in", "net": "NET: return hits the net", "long": "LONG: return lands out",
          "volley": "VOLLEY: hit before the bounce", "miss": "MISS", "timeout": "TIMEOUT"}


class RecordingEnv(ServeReturnEnv):
    """Records ball and paddle state at every 1 ms physics step (including the post-hit flight)."""

    def _read_ball(self):
        super()._read_ball()
        self.log.append((*self.ball_x, *self.sim.pad_x()[0], self.sim.pad_angle()[0]))

    def reset(self, seed=None, options=None):
        self.log = []
        return super().reset(seed=seed, options=options)


def play(model, env, seed):
    """One episode -> (array of (ball x, y, paddle x, y, angle) per 1 ms, outcome)."""
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
        done = term or trunc
    return np.array(env.log), info["outcome"]


def draw_court(ax):
    ax.add_collection3d(Poly3DCollection([[(0, 0, 0), (L, 0, 0), (L, W, 0), (0, W, 0)]],
                                         facecolor="#2f6f8f", edgecolor="none", alpha=0.9))
    line = dict(color="white", lw=1.5)
    for x in (0, L, cfg.NET_X - cfg.KITCHEN, cfg.NET_X + cfg.KITCHEN):
        ax.plot([x, x], [0, W], [0, 0], **line)
    for y in (0, W):
        ax.plot([0, L], [y, y], [0, 0], **line)
    for x0, x1 in ((0, cfg.NET_X - cfg.KITCHEN), (cfg.NET_X + cfg.KITCHEN, L)):
        ax.plot([x0, x1], [MID, MID], [0, 0], **line)
    nx, h = cfg.NET_X, cfg.NET_HEIGHT
    ax.add_collection3d(Poly3DCollection([[(nx, -0.3, 0), (nx, W + 0.3, 0), (nx, W + 0.3, h), (nx, -0.3, h)]],
                                         facecolor="0.85", edgecolor="0.3", alpha=0.35))
    ax.plot([nx, nx], [-0.3, W + 0.3], [h, h], color="white", lw=2)


def paddle_verts(px, py, angle):
    # The 2D paddle is a segment perpendicular to its face normal; give it 0.2 m of width in 3D.
    along = np.array([-np.sin(angle), np.cos(angle)]) * cfg.PADDLE_HALF_LENGTH
    c = [(px + s * along[0], MID + w, py + s * along[1]) for s, w in ((-1, -.1), (1, -.1), (1, .1), (-1, .1))]
    return [c]


def render(clips, path):
    w, h = cfg.RENDER_SIZE
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor="#101418")
    # mplot3d draws in a square; make the axes a square as wide as the frame so nothing is cropped.
    tall = w / h
    ax = fig.add_axes([0, (1 - tall) / 2, 1, tall], projection="3d", facecolor="#101418")
    ax.set_axis_off()
    ax.computed_zorder = False  # draw in add order: court, lines, paddle, net, ball
    ax.set_xlim(-0.5, L + 0.5); ax.set_ylim(-0.5, W + 0.5); ax.set_zlim(0, 3)
    ax.set_box_aspect((L + 1, W + 1, 3), zoom=1.05)
    draw_court(ax)
    ball, = ax.plot([], [], [], "o", color="#e8ff3a", ms=8, zorder=10)
    shadow, = ax.plot([], [], [], "o", color="black", alpha=0.4, ms=6)
    trail, = ax.plot([], [], [], "-", color="#e8ff3a", alpha=0.5, lw=1.5)
    paddle = Poly3DCollection(paddle_verts(*cfg.PADDLE_START, cfg.PADDLE_START_ANGLE),
                              facecolor="#ff5a36", edgecolor="white", zorder=5)
    ax.add_collection3d(paddle)
    title = fig.text(0.03, 0.93, "", color="white", fontsize=18, weight="bold")
    sub = fig.text(0.03, 0.89, "", color="0.75", fontsize=12)
    result = fig.text(0.97, 0.93, "", color="white", fontsize=18, weight="bold", ha="right")

    total = sum(len(range(0, len(log), STRIDE)) for *_, log, _ in clips)
    hold = round(cfg.RENDER_HOLD_S * cfg.RENDER_FPS)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), cfg.RENDER_FPS, (w, h))
    frame_i = 0
    for head, subtitle, log, outcome in clips:
        title.set_text(head); sub.set_text(subtitle); result.set_text("")
        idx = list(range(0, len(log), STRIDE))
        for k, i in enumerate(idx):
            bx, by, px, py, a = log[i]
            ball.set_data_3d([bx], [MID], [by])
            shadow.set_data_3d([bx], [MID], [0])
            t = log[idx[max(0, k - TRAIL)]:i + 1:STRIDE]
            trail.set_data_3d(t[:, 0], np.full(len(t), MID), t[:, 1])
            paddle.set_verts(paddle_verts(px, py, a))
            last = k == len(idx) - 1
            if last:
                result.set_text(LABELS[outcome])
                result.set_color("#5dff7a" if outcome == "in" else "#ff5a5a")
            ax.view_init(elev=24, azim=-62 + 30 * frame_i / total)  # slow orbit over the whole video
            fig.canvas.draw()
            frame = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
            for _ in range(hold if last else 1):
                out.write(frame)
            frame_i += 1
    out.release()
    plt.close(fig)


def to_gif(mp4, gif, width=640, every=4):
    """README preview: 1/4 of the frames at half size, 64 colors (octree keeps the small ball/paddle colors)."""
    cap, frames, i = cv2.VideoCapture(str(mp4)), [], 0
    while (frame := cap.read()[1]) is not None:
        if i % every == 0:
            rgb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (width, width * frame.shape[0] // frame.shape[1]),
                             interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(rgb).quantize(64, method=Image.Quantize.FASTOCTREE))
        i += 1
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=round(1000 * every / cfg.RENDER_FPS), loop=0)


def main():
    clips = []
    for params, head in (("calibrated", "Policy trained on CALIBRATED physics"),
                         ("uncalibrated", "Policy trained on UNCALIBRATED physics")):
        model = PPO.load(model_path(params, "batched", cfg.RENDER_MODEL_SEED), device="cpu")
        env = RecordingEnv(drag_cd=cfg.DRAG_CD_CALIB, restitution=cfg.RESTITUTION_CALIB)
        for n, s in enumerate(cfg.RENDER_SERVE_SEEDS, 1):
            log, outcome = play(model, env, s)
            assert len(log) > 100 and outcome in LABELS, (params, s, len(log), outcome)
            print(f"{params} serve {n}: {outcome} ({len(log)} ms)")
            clips.append((head, f"Serve {n} of {len(cfg.RENDER_SERVE_SEEDS)}, played on the calibrated sim "
                                f"(Cd {cfg.DRAG_CD_CALIB:.3f}, e {cfg.RESTITUTION_CALIB:.3f})", log, outcome))
    path = "results/videos/pickleball_3d.mp4"
    render(clips, path)
    to_gif(path, "results/videos/pickleball_3d.gif")
    print("wrote", path, "and results/videos/pickleball_3d.gif")


if __name__ == "__main__":
    main()
