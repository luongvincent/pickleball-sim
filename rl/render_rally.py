"""3D video of the trained rally policy (Phase 8): python -m rl.render_rally -> results/videos/rally_3d.mp4 (+ .gif)

Plays RENDER_RALLY_SEEDS rallies (seeds fixed in advance, shown whatever happens) with the policy of
training seed RENDER_RALLY_MODEL_SEED. Everything comes from the sim's observations except two
render-only aids, drawn for readability and not part of the physics:
  - the opponent's paddle: the opponent is a scripted shot generator with no paddle, so one is drawn
    gliding between its hit points and meeting the ball at each hit;
  - the spin dot: a dot circling the ball at the ball's spin rate (offset exaggerated to be visible).
"""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from stable_baselines3 import PPO

import config as cfg
from rl.evaluate_rally import KINDS, model_path
from rl.rally_env import RallyEnv
from rl.render3d import MID, L, W, draw_court, paddle_verts, to_gif

P, CONTROL_DT = cfg.RL_OBS_POS_SCALE, cfg.DT * cfg.SUBSTEPS
SPIN_DOT_R = 0.12            # m, render-only offset of the spin dot from the ball center
OUTCOMES = {"cap": f"RALLY CAP: {cfg.RALLY_MAX_RETURNS} returns", "opp_fault": "OPPONENT FAULT",
            "net": "AGENT: into the net", "long": "AGENT: return long", "miss": "AGENT: missed",
            "volley": "AGENT: illegal volley", "kitchen_volley": "AGENT: volley in the kitchen",
            "timeout": "AGENT: timeout", "double_hit": "AGENT: double hit"}


def play(model, seed):
    """One rally -> (frames: list of obs rows (12,), info at the end)."""
    env = RallyEnv(1, device="cpu", rngs=[np.random.default_rng(seed)])
    obs = env.reset()
    frames = [obs[0]]
    while True:
        obs, _, done, info = env.step(model.predict(obs, deterministic=True)[0])
        if done[0]:
            frames.append(info[0]["terminal_observation"])
            return np.array(frames), info[0]
        frames.append(obs[0])


def opponent_hits(frames):
    """Frame indices where the opponent hits: the serve (frame 0) and every 0 -> 1 flip of the
    incoming flag."""
    inc = frames[:, 10]
    return [0] + [k for k in range(1, len(frames)) if inc[k] == 1 and inc[k - 1] == 0]


def render(rallies, path):
    w_px, h_px = cfg.RENDER_SIZE
    fig = plt.figure(figsize=(w_px / 100, h_px / 100), dpi=100, facecolor="#101418")
    tall = w_px / h_px
    ax = fig.add_axes([0, (1 - tall) / 2, 1, tall], projection="3d", facecolor="#101418")
    ax.set_axis_off()
    ax.computed_zorder = False
    ax.set_xlim(-0.5, L + 0.5); ax.set_ylim(-0.5, W + 0.5); ax.set_zlim(0, 3)
    ax.set_box_aspect((L + 1, W + 1, 3), zoom=1.05)
    draw_court(ax)
    ball, = ax.plot([], [], [], "o", color="#e8ff3a", ms=8, zorder=10)
    dot, = ax.plot([], [], [], "o", color="#ff3ad1", ms=3.5, zorder=11)
    shadow, = ax.plot([], [], [], "o", color="black", alpha=0.4, ms=6)
    trail, = ax.plot([], [], [], "-", color="#e8ff3a", alpha=0.5, lw=1.5)
    agent = Poly3DCollection(paddle_verts(*cfg.PADDLE_START, cfg.PADDLE_START_ANGLE),
                             facecolor="#ff5a36", edgecolor="white", zorder=5)
    opp = Poly3DCollection(paddle_verts(cfg.SERVE_X, cfg.SERVE_Y, 0.0), facecolor="#36a2ff",
                           edgecolor="white", zorder=5)
    ax.add_collection3d(agent); ax.add_collection3d(opp)
    title = fig.text(0.03, 0.93, "", color="white", fontsize=18, weight="bold")
    sub = fig.text(0.03, 0.89, "", color="0.75", fontsize=12)
    shot = fig.text(0.03, 0.84, "", color="#36a2ff", fontsize=14, weight="bold")
    result = fig.text(0.97, 0.93, "", color="white", fontsize=18, weight="bold", ha="right")
    fig.text(0.97, 0.03, "blue paddle and spin dot: render-only", color="0.55", fontsize=10, ha="right")

    total = sum(len(f) for f, _ in rallies) // cfg.RENDER_RALLY_STRIDE
    hold = round(cfg.RENDER_HOLD_S * cfg.RENDER_FPS)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), cfg.RENDER_FPS, (w_px, h_px))
    frame_i = 0
    for r, (frames, info) in enumerate(rallies, 1):
        bx, by = frames[:, 0] / P, frames[:, 1] / P
        px, py = frames[:, 4] / P, frames[:, 5] / P
        pa = np.arctan2(frames[:, 7], frames[:, 6])
        theta = np.cumsum(frames[:, 9] / cfg.SPIN_OBS_SCALE * CONTROL_DT)
        hits = opponent_hits(frames)
        kinds = [KINDS[k + 1] for k in info["faced_kinds"]]
        # Render-only opponent paddle: at each hit point, gliding linearly between them.
        hx, hy = np.interp(np.arange(len(frames)), hits, bx[hits]), np.interp(np.arange(len(frames)), hits, by[hits])
        title.set_text(f"Rally {r} of {len(rallies)}: PPO agent (orange) vs scripted opponent (blue)")
        sub.set_text(f"Calibrated sim with ball spin, policy seed {cfg.RENDER_RALLY_MODEL_SEED}, rally seed "
                     f"{cfg.RENDER_RALLY_SEEDS[r - 1]}")
        result.set_text("")
        idx = list(range(0, len(frames), cfg.RENDER_RALLY_STRIDE))
        if idx[-1] != len(frames) - 1:
            idx.append(len(frames) - 1)
        for k, i in enumerate(idx):
            n_hit = sum(h <= i for h in hits)
            label = kinds[n_hit - 1] if n_hit - 1 < len(kinds) else ""
            shot.set_text(f"Shot {2 * n_hit - 1}: opponent {label}" + (f"   agent returns: "
                          f"{sum(1 for h in hits[1:] if h <= i)}" if n_hit > 1 else ""))
            ball.set_data_3d([bx[i]], [MID], [by[i]])
            dot.set_data_3d([bx[i] + SPIN_DOT_R * np.cos(theta[i])], [MID], [by[i] + SPIN_DOT_R * np.sin(theta[i])])
            shadow.set_data_3d([bx[i]], [MID], [0])
            t0 = idx[max(0, k - 20)]
            trail.set_data_3d(bx[t0:i + 1], np.full(i + 1 - t0, MID), by[t0:i + 1])
            agent.set_verts(paddle_verts(px[i], py[i], pa[i]))
            opp.set_verts(paddle_verts(hx[i] - 0.15, hy[i], 0.0))
            last = k == len(idx) - 1
            if last:
                result.set_text(OUTCOMES.get(info["outcome"], info["outcome"]))
                result.set_color("#5dff7a" if info["outcome"] in ("cap", "opp_fault") else "#ff5a5a")
            ax.view_init(elev=24, azim=-62 + 30 * frame_i / max(total, 1))
            fig.canvas.draw()
            img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
            for _ in range(hold if last else 1):
                out.write(img)
            frame_i += 1
    out.release()
    plt.close(fig)


def main():
    model = PPO.load(model_path(cfg.RENDER_RALLY_MODEL_SEED), device="cpu")
    rallies = []
    for s in cfg.RENDER_RALLY_SEEDS:
        frames, info = play(model, s)
        print(f"rally seed {s}: {info['outcome']}, {info['returns']} returns, {len(frames)} steps")
        rallies.append((frames, info))
    path = "results/videos/rally_3d.mp4"
    render(rallies, path)
    to_gif(path, "results/videos/rally_3d.gif", every=2)
    print("wrote", path, "and results/videos/rally_3d.gif")


if __name__ == "__main__":
    main()
