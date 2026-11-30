"""Train PPO to return serves, on either the calibrated or the uncalibrated sim.

Run from the repo root:
  python -m rl.train --params calibrated [--seed 1]          # batched env (default, fast)
  python -m rl.train --params uncalibrated --backend subproc # Phase 5 setup: 6 x 1-env processes
Outputs: results/models/ppo_<params>[_batched_s<seed>].zip and .json (timesteps, wall time, Cd/e).
The subproc backend writes the unsuffixed names, which hold the Phase 5 results.
"""
import argparse
import json
import os
import time

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

import config as cfg
from rl.batch_env import BatchServeEnv
from rl.env import ServeReturnEnv

PARAMS = {"calibrated": (cfg.DRAG_CD_CALIB, cfg.RESTITUTION_CALIB),
          "uncalibrated": (cfg.DRAG_CD_INIT, cfg.RESTITUTION_INIT)}


def model_path(params, backend, seed=cfg.RL_SEED):
    """Batched runs carry their seed; the subproc (Phase 5) runs are seed RL_SEED only."""
    return f"results/models/ppo_{params}" + (f"_batched_s{seed}" if backend == "batched" else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", choices=PARAMS, required=True)
    ap.add_argument("--backend", choices=["batched", "subproc"], default="batched")
    ap.add_argument("--timesteps", type=int, default=cfg.RL_TIMESTEPS)
    ap.add_argument("--seed", type=int, default=cfg.RL_SEED, help="batched backend only")
    args = ap.parse_args()
    cd, e = PARAMS[args.params]
    seed = args.seed if args.backend == "batched" else cfg.RL_SEED

    if args.backend == "batched":
        # VecMonitor gives the same ep_rew_mean / ep_len_mean logs as make_vec_env's Monitor.
        venv = VecMonitor(BatchServeEnv(cfg.RL_BATCH_N_ENVS, device=cfg.RL_BATCH_DEVICE,
                                        drag_cd=cd, restitution=e, seed=seed))
        n_envs, n_steps = cfg.RL_BATCH_N_ENVS, cfg.RL_BATCH_N_STEPS
    else:
        # One process per env: each env is a 1-ball Warp sim bound by Python/launch overhead.
        venv = make_vec_env(ServeReturnEnv, n_envs=cfg.RL_N_ENVS, seed=seed,
                            env_kwargs={"drag_cd": cd, "restitution": e}, vec_env_cls=SubprocVecEnv)
        n_envs, n_steps = cfg.RL_N_ENVS, 2048  # SB3 default n_steps
    model = PPO("MlpPolicy", venv, n_steps=n_steps, seed=seed, device="cpu", verbose=1)
    t0 = time.perf_counter()
    model.learn(total_timesteps=args.timesteps)
    wall = time.perf_counter() - t0
    venv.close()

    os.makedirs("results/models", exist_ok=True)
    path = model_path(args.params, args.backend, seed)
    model.save(path)
    with open(path + ".json", "w") as f:
        json.dump({"params": args.params, "drag_cd": cd, "restitution": e, "backend": args.backend,
                   "seed": seed,
                   "timesteps": model.num_timesteps, "n_envs": n_envs, "n_steps": n_steps,
                   "wall_s": wall}, f, indent=2)
    print(f"saved {path}.zip  ({wall / 60:.1f} min)")


if __name__ == "__main__":  # guard required: SubprocVecEnv spawns workers that re-import this file
    main()
