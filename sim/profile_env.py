"""Where does one batched RL env step spend its time on the GPU? Kernel vs host<->device copies vs host.

Uses Warp's CUDA activity timing (wp.timing_begin/timing_end, CUDA events per kernel and memcpy).
Nsight Systems 2022.4 could not trace this setup (driver 13.0): it recorded no kernels.
GPU times are measured on the device; "host" is wall time minus kernel and copy time (Python, numpy
rewards, launch and sync overhead). Event timing adds some overhead, so wall times run a little
above results/phase6_batched/benchmarks.json.

Run from the repo root:  python -m sim.profile_env
Output: results/phase6_batched/profile_env.json
"""
import json
import time

import numpy as np
import warp as wp

import config as cfg
from rl.batch_env import BatchServeEnv


def profile(n, steps=cfg.BENCH_STEPS):
    env = BatchServeEnv(n, device="cuda:0", seed=0)
    env.reset()
    acts = np.random.default_rng(0).uniform(-1, 1, (cfg.BENCH_WARMUP + steps, n, 3)).astype(np.float32)
    for a in acts[:cfg.BENCH_WARMUP]:          # untimed: first launch compiles/loads the kernel
        env.step_async(a)
        env.step_wait()
    wp.synchronize()

    wp.timing_begin(cuda_filter=wp.TIMING_KERNEL | wp.TIMING_MEMCPY)
    t0 = time.perf_counter()
    for a in acts[cfg.BENCH_WARMUP:]:
        env.step_async(a)
        env.step_wait()
    wp.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1e3 / steps
    res = wp.timing_end()

    kern = [r.elapsed for r in res if r.filter == wp.TIMING_KERNEL]
    copy = [r.elapsed for r in res if r.filter == wp.TIMING_MEMCPY]
    k_ms, c_ms = sum(kern) / steps, sum(copy) / steps
    return {"wall_ms_per_step": wall_ms, "kernel_ms_per_step": k_ms, "copy_ms_per_step": c_ms,
            "host_ms_per_step": wall_ms - k_ms - c_ms,
            "kernels_per_step": len(kern) / steps, "copies_per_step": len(copy) / steps}


def main():
    wp.config.quiet = True
    wp.init()
    out = {"device": wp.get_device("cuda:0").name, "steps": cfg.BENCH_STEPS,
           "by_n": {str(n): profile(n) for n in cfg.BENCH_NS if n > 1}}
    for n, r in out["by_n"].items():
        w = r["wall_ms_per_step"]
        print(f"N={n:>4}: {w:.3f} ms/step | kernel {r['kernel_ms_per_step']/w:5.1%}  "
              f"copies {r['copy_ms_per_step']/w:5.1%} ({r['copies_per_step']:.0f}/step)  "
              f"host {r['host_ms_per_step']/w:5.1%} | copies/kernel {r['copy_ms_per_step']/r['kernel_ms_per_step']:.1f}x")
    with open("results/phase6_batched/profile_env.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
