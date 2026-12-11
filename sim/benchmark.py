"""Throughput benchmarks: CPU vs GPU at N = 1 / 64 / 512 / 4096 parallel envs.

Three measurements, each over BENCH_STEPS control steps after BENCH_WARMUP untimed ones, with
wp.synchronize() around the timed region (GPU launches are asynchronous):
  1. physics kernel: BatchSim.step, no host copies. Reported in 1 ms physics steps/s.
  2. RL env: rl/batch_env.py with random actions, including host copies, rewards and auto-reset.
     Reported in control steps/s (1 control step = SUBSTEPS physics steps), the unit PPO counts.
  3. Reference: the 1-env rl/env.py (CPU), which checks events on the host after every 1 ms step.
Also copies the PPO training wall times from results/models/*.json, if present.

Run from the repo root:  python -m sim.benchmark
Outputs: results/phase6_batched/benchmarks.json, results/phase6_batched/benchmarks.png
"""
import glob
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import warp as wp

import config as cfg
from rl.batch_env import BatchServeEnv
from rl.env import ServeReturnEnv
from sim.physics import BatchSim, sample_serves

COLORS = {"cpu": "#2a78d6", "cuda:0": "#eb6834"}   # categorical slots 1-2, validated together
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def timed(step, n_steps):
    for _ in range(cfg.BENCH_WARMUP):
        step()
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        step()
    wp.synchronize()
    return time.perf_counter() - t0


def bench_physics(device, n):
    sim = BatchSim(n, device=device)
    sim.reset(*sample_serves(n, np.random.default_rng(0)))
    dt = timed(lambda: sim.step(), cfg.BENCH_STEPS)
    return n * cfg.BENCH_STEPS * cfg.SUBSTEPS / dt


def bench_env(device, n):
    env = BatchServeEnv(n, device=device, seed=0)
    env.reset()
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, (cfg.BENCH_STEPS + cfg.BENCH_WARMUP, n, 3)).astype(np.float32)
    k = iter(range(len(actions)))

    def step():
        env.step_async(actions[next(k)])
        env.step_wait()
    return n * cfg.BENCH_STEPS / timed(step, cfg.BENCH_STEPS)


def bench_single_env():
    env = ServeReturnEnv()
    env.reset(seed=0)
    rng = np.random.default_rng(0)

    def step():
        _, _, term, trunc, _ = env.step(rng.uniform(-1, 1, 3))
        if term or trunc:
            env.reset()
    return cfg.BENCH_STEPS / timed(step, cfg.BENCH_STEPS)


def plot(res, path):
    # Separate y-axes: the panels count different units (physics steps vs control steps).
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    panels = [("physics_steps_per_s", "Physics kernel (no host copies)", "1 ms physics steps / s"),
              ("env_steps_per_s", "RL env step (copies, rewards, resets)", "control steps / s")]
    ns = list(cfg.BENCH_NS)
    for ax, (key, title, ylabel) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        devs = [d for d in cfg.BENCH_DEVICES if d in res[key]]
        last = {d: res[key][d][str(ns[-1])] for d in devs}
        for dev in devs:
            y = [res[key][dev][str(n)] for n in ns]
            label = "CPU" if dev == "cpu" else "GPU"
            ax.plot(ns, y, color=COLORS[dev], lw=2, marker="o", ms=8, mec=SURFACE, mew=2, label=label)
            # Direct label at the line end, nudged above/below so near-equal end values don't collide.
            dy = 7 if last[dev] >= max(last.values()) else -7
            ax.annotate(label, (ns[-1], y[-1]), xytext=(8, dy), textcoords="offset points",
                        va="center", color=INK, fontsize=10)   # text stays in ink, not series color
        if key == "env_steps_per_s":
            ref = res["single_env_cpu_steps_per_s"]
            ax.axhline(ref, color=INK2, lw=1, ls="--")
            ax.annotate(f"1-env reference ({ref:,.0f}/s)", (ns[0], ref), xytext=(0, 6),
                        textcoords="offset points", color=INK2, fontsize=9)
        ax.set(xscale="log", yscale="log", title=title, xlabel="parallel envs N")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.set_ylabel(ylabel, color=INK2)
        ax.title.set_color(INK)
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.tick_params(colors=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def main():
    wp.config.quiet = True
    wp.init()
    devices = [d for d in cfg.BENCH_DEVICES if d == "cpu" or wp.is_cuda_available()]
    res = {"bench_steps": cfg.BENCH_STEPS, "substeps": cfg.SUBSTEPS,
           "devices": {d: wp.get_device(d).name for d in devices},
           "physics_steps_per_s": {}, "env_steps_per_s": {}}
    for dev in devices:
        res["physics_steps_per_s"][dev], res["env_steps_per_s"][dev] = {}, {}
        for n in cfg.BENCH_NS:
            res["physics_steps_per_s"][dev][str(n)] = bench_physics(dev, n)
            res["env_steps_per_s"][dev][str(n)] = bench_env(dev, n)
            print(f"{dev:7s} N={n:5d}  physics {res['physics_steps_per_s'][dev][str(n)]:14,.0f}/s"
                  f"  env {res['env_steps_per_s'][dev][str(n)]:12,.0f}/s")
    res["single_env_cpu_steps_per_s"] = bench_single_env()
    print(f"1-env reference (rl/env.py, CPU): {res['single_env_cpu_steps_per_s']:,.0f} control steps/s")
    res["training"] = {}
    for path in sorted(glob.glob("results/models/ppo_*.json")):
        with open(path) as f:
            m = json.load(f)
        res["training"][path.split("/")[-1].split("\\")[-1][:-5]] = {
            k: m.get(k) for k in ("backend", "params", "timesteps", "n_envs", "wall_s")}
    with open("results/phase6_batched/benchmarks.json", "w") as f:
        json.dump(res, f, indent=2)
    plot(res, "results/phase6_batched/benchmarks.png")
    print("saved results/phase6_batched/benchmarks.json, results/phase6_batched/benchmarks.png")


if __name__ == "__main__":
    main()
