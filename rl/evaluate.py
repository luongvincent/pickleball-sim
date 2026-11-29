"""Evaluate trained models on the CALIBRATED sim (headline) and on every sim (control): the same
RL_EVAL_SERVES seeded serves for each.

Success = a legal return (serve bounced first) that lands in the opponent's half, 0 <= x < NET_X.
Run from the repo root:  python -m rl.evaluate   (after both rl.train runs)
Output: results/rl.json
"""
import collections
import json

import numpy as np
from stable_baselines3 import PPO

import config as cfg
from rl.env import ServeReturnEnv
from rl.train import PARAMS


def evaluate(model, env):
    outcomes, land_err = collections.Counter(), []
    for i in range(cfg.RL_EVAL_SERVES):
        obs, _ = env.reset(seed=cfg.RL_EVAL_SEED + i)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        outcomes[info["outcome"]] += 1
        if info["outcome"] == "in":
            land_err.append(info["land_err"])
    n = cfg.RL_EVAL_SERVES
    return {"success_pct": 100 * outcomes["in"] / n,
            "outcomes_pct": {k: 100 * v / n for k, v in sorted(outcomes.items())},
            "mean_land_err_m_in_court": float(np.mean(land_err)) if land_err else None}


def main():
    results = {"eval_params": {"drag_cd": cfg.DRAG_CD_CALIB, "restitution": cfg.RESTITUTION_CALIB},
               "eval_serves": cfg.RL_EVAL_SERVES, "eval_seed": cfg.RL_EVAL_SEED,
               "success": "legal return landing in the opponent's half (0 <= x < NET_X)"}
    for name in PARAMS:
        path = f"results/models/ppo_{name}"
        with open(path + ".json") as f:
            train = json.load(f)
        model = PPO.load(path, device="cpu")
        # Headline: every model on the calibrated sim. Control: every model on every sim, so a
        # gap can be told apart from a run that's bad everywhere (its own-sim score shows that).
        by_sim = {sim: evaluate(model, ServeReturnEnv(*PARAMS[sim])) for sim in PARAMS}
        results[f"trained_on_{name}"] = {"train": train, **by_sim["calibrated"], "on_each_sim": by_sim}
        for sim, r in by_sim.items():
            print(f"trained on {name:12s} | eval on {sim:12s}: success {r['success_pct']:5.1f}%"
                  f"  land err {r['mean_land_err_m_in_court'] or float('nan'):.2f} m  {r['outcomes_pct']}")
    with open("results/rl.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved results/rl.json")


if __name__ == "__main__":
    main()
