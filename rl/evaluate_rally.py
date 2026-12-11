"""Evaluate rally policies (Phase 8): python -m rl.evaluate_rally -> results/phase8_rally/rally.json

Rally i draws its serve and every opponent shot from default_rng(RALLY_EVAL_SEED + i), the same
for every model (until the rallies diverge with the agent's own shots). Deterministic policy;
only each env's first rally counts.
"""
import collections
import json
import os

import numpy as np
from stable_baselines3 import PPO

import config as cfg
from rl.opponent import SHOT_TYPES
from rl.rally_env import RallyEnv

KINDS = ("serve",) + SHOT_TYPES        # faced/returned kind -1 is the serve
OUT = "results/phase8_rally/rally.json"


def model_path(seed):
    return f"results/models/ppo_rally_s{seed}"


def evaluate_rally(model, n=cfg.RALLY_EVAL_RALLIES):
    env = RallyEnv(n, device=cfg.RL_BATCH_DEVICE,
                   rngs=[np.random.default_rng(cfg.RALLY_EVAL_SEED + i) for i in range(n)])
    obs = env.reset()
    first = [None] * n
    while any(f is None for f in first):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = env.step(action)
        for i in np.flatnonzero(dones):
            if first[i] is None:
                first[i] = infos[i]
    outcomes = collections.Counter(f["outcome"] for f in first)
    faced, returned = collections.Counter(), collections.Counter()
    for f in first:
        faced.update(KINDS[k + 1] for k in f["faced_kinds"])
        returned.update(KINDS[k + 1] for k in f["returned_kinds"])
    returns = np.array([f["returns"] for f in first])
    return {"mean_returns": float(returns.mean()),
            "cap_pct": 100 * outcomes["cap"] / n,
            "opp_fault_pct": 100 * outcomes["opp_fault"] / n,
            "outcomes_pct": {k: 100 * v / n for k, v in sorted(outcomes.items())},
            "return_success_pct_by_kind": {k: (100 * returned[k] / faced[k] if faced[k] else None) for k in KINDS},
            "faced_by_kind": {k: faced[k] for k in KINDS}}


def main():
    results = {"eval_rallies": cfg.RALLY_EVAL_RALLIES, "eval_seed": cfg.RALLY_EVAL_SEED,
               "max_returns": cfg.RALLY_MAX_RETURNS, "seeds": cfg.RL_SEEDS, "per_seed": {}}
    for seed in cfg.RL_SEEDS:
        with open(model_path(seed) + ".json") as f:
            train = json.load(f)
        r = evaluate_rally(PPO.load(model_path(seed), device="cpu"))
        results["per_seed"][seed] = {"train": train, **r}
        print(f"seed {seed}: mean returns {r['mean_returns']:.2f}  cap {r['cap_pct']:.1f}%  "
              f"by kind {r['return_success_pct_by_kind']}  outcomes {r['outcomes_pct']}")
    per = results["per_seed"].values()
    results["summary"] = {
        "mean_returns_per_seed": [r["mean_returns"] for r in per],
        "mean_returns_mean": float(np.mean([r["mean_returns"] for r in per])),
        "cap_pct_per_seed": [r["cap_pct"] for r in per],
        "return_success_pct_by_kind_per_seed": {k: [r["return_success_pct_by_kind"][k] for r in per] for k in KINDS}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
