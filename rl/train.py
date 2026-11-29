"""Train PPO to return serves, on either the calibrated or the uncalibrated sim.

Run from the repo root:
  python -m rl.train --params calibrated
  python -m rl.train --params uncalibrated
Outputs: results/models/ppo_<params>.zip and .json (timesteps, wall time, Cd/e used).
"""
import argparse
import json
import os
import time

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

import config as cfg
from rl.env import ServeReturnEnv

PARAMS = {"calibrated": (cfg.DRAG_CD_CALIB, cfg.RESTITUTION_CALIB),
          "uncalibrated": (cfg.DRAG_CD_INIT, cfg.RESTITUTION_INIT)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", choices=PARAMS, required=True)
    ap.add_argument("--timesteps", type=int, default=cfg.RL_TIMESTEPS)
    args = ap.parse_args()
    cd, e = PARAMS[args.params]

    # One process per env: each env is a 1-ball Warp sim bound by Python/launch overhead.
    venv = make_vec_env(ServeReturnEnv, n_envs=cfg.RL_N_ENVS, seed=cfg.RL_SEED,
                        env_kwargs={"drag_cd": cd, "restitution": e}, vec_env_cls=SubprocVecEnv)
    model = PPO("MlpPolicy", venv, seed=cfg.RL_SEED, device="cpu", verbose=1)
    t0 = time.perf_counter()
    model.learn(total_timesteps=args.timesteps)
    wall = time.perf_counter() - t0
    venv.close()

    os.makedirs("results/models", exist_ok=True)
    path = f"results/models/ppo_{args.params}"
    model.save(path)
    with open(path + ".json", "w") as f:
        json.dump({"params": args.params, "drag_cd": cd, "restitution": e,
                   "timesteps": model.num_timesteps, "n_envs": cfg.RL_N_ENVS, "wall_s": wall}, f, indent=2)
    print(f"saved {path}.zip  ({wall / 60:.1f} min)")


if __name__ == "__main__":  # guard required: SubprocVecEnv spawns workers that re-import this file
    main()
