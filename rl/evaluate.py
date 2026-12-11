"""Evaluate trained models on the CALIBRATED sim (headline) and on every sim (control): the same
RL_EVAL_SERVES seeded serves for each.

Success = a legal return (serve bounced first) that lands in the opponent's half, 0 <= x < NET_X.
Serve i is sample_serves(1, default_rng(RL_EVAL_SEED + i)), exactly what ServeReturnEnv.reset(seed=
RL_EVAL_SEED + i) draws. All serves run at once in the batched env (equivalent, see tests/test_rl.py).
Run from the repo root (after training):
  python -m rl.evaluate                     # batched models, all RL_SEEDS -> results/phase6_batched/rl_batched.json
  python -m rl.evaluate --backend subproc   # Phase 5 models         -> results/phase5_rl/rl.json
"""
import argparse
import collections
import json

import numpy as np
from scipy import stats
from stable_baselines3 import PPO

import config as cfg
from rl.batch_env import BatchServeEnv
from rl.train import PARAMS, model_path
from sim.physics import sample_serves


def eval_serves():
    serves = [sample_serves(1, np.random.default_rng(cfg.RL_EVAL_SEED + i)) for i in range(cfg.RL_EVAL_SERVES)]
    return np.concatenate([s[0] for s in serves]), np.concatenate([s[1] for s in serves])


def evaluate(model, drag_cd, restitution):
    n = cfg.RL_EVAL_SERVES
    env = BatchServeEnv(n, device=cfg.RL_BATCH_DEVICE, drag_cd=drag_cd, restitution=restitution)
    obs = env.start_episodes(np.arange(n), *eval_serves())
    first = [None] * n  # each env's first finished episode; later (auto-reset) ones are ignored
    while any(f is None for f in first):
        action, _ = model.predict(obs, deterministic=True)
        env.step_async(action)
        obs, _, dones, infos = env.step_wait()
        for i in np.flatnonzero(dones):
            if first[i] is None:
                first[i] = infos[i]
    outcomes = collections.Counter(f["outcome"] for f in first)
    land_err = [f["land_err"] for f in first if f["outcome"] == "in"]
    return {"success_pct": 100 * outcomes["in"] / n,
            "outcomes_pct": {k: 100 * v / n for k, v in sorted(outcomes.items())},
            "mean_land_err_m_in_court": float(np.mean(land_err)) if land_err else None}


def summarize(per_seed):
    """Success across training seeds: mean, 95% t-interval half-width, and every seed's value.
    Seeds are the unit of variation here: with 1000 serves the serve-sampling noise on one model
    is <= 1.6 pts (binomial), far below what separate training runs differ by."""
    s = np.array([r["success_pct"] for r in per_seed])
    half = float(stats.t.ppf(0.975, len(s) - 1) * s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else None
    keys = sorted({k for r in per_seed for k in r["outcomes_pct"]})
    return {"success_mean": float(s.mean()), "success_ci95_halfwidth": half,
            "success_per_seed": s.tolist(),
            "outcomes_pct_mean": {k: float(np.mean([r["outcomes_pct"].get(k, 0.0) for r in per_seed]))
                                  for k in keys}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["batched", "subproc"], default="batched")
    args = ap.parse_args()
    seeds = cfg.RL_SEEDS if args.backend == "batched" else (cfg.RL_SEED,)
    results = {"eval_params": {"drag_cd": cfg.DRAG_CD_CALIB, "restitution": cfg.RESTITUTION_CALIB},
               "eval_serves": cfg.RL_EVAL_SERVES, "eval_seed": cfg.RL_EVAL_SEED, "train_seeds": seeds,
               "success": "legal return landing in the opponent's half (0 <= x < NET_X)"}
    for name in PARAMS:
        per_seed = {}
        for seed in seeds:
            path = model_path(name, args.backend, seed)
            with open(path + ".json") as f:
                train = json.load(f)
            model = PPO.load(path, device="cpu")
            # Every model on every sim: the own-sim score tells a real gap apart from a bad run.
            per_seed[seed] = {"train": train, "on_each_sim": {sim: evaluate(model, *PARAMS[sim])
                                                              for sim in PARAMS}}
        summary = {sim: summarize([per_seed[s]["on_each_sim"][sim] for s in seeds]) for sim in PARAMS}
        results[f"trained_on_{name}"] = {"summary": summary, "per_seed": per_seed}
        for sim, r in summary.items():   # headline row: eval on the calibrated sim
            ci = f" ± {r['success_ci95_halfwidth']:.1f}" if r["success_ci95_halfwidth"] is not None else ""
            print(f"trained on {name:12s} | eval on {sim:12s}: success {r['success_mean']:5.1f}%{ci}"
                  f"  per seed {r['success_per_seed']}  outcomes {r['outcomes_pct_mean']}")
    if len(seeds) > 1:
        # Headline test on the calibrated sim. Rank-based (Mann-Whitney U, exact): per-seed success
        # is bounded and can be bimodal (a policy either copes with the other physics or doesn't),
        # where a t-interval misleads.
        a, b = (results[f"trained_on_{n}"]["summary"]["calibrated"]["success_per_seed"] for n in PARAMS)
        test = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact")
        results["calibrated_vs_uncalibrated_on_calibrated_sim"] = {
            "mean_diff_pts": float(np.mean(a) - np.mean(b)),
            "mann_whitney_u": float(test.statistic), "p_two_sided": float(test.pvalue)}
        print(f"on the calibrated sim: calibrated-trained beats uncalibrated-trained by "
              f"{np.mean(a) - np.mean(b):.1f} pts, Mann-Whitney U = {test.statistic:.0f}, p = {test.pvalue:.3f}")
    out = "results/phase5_rl/rl.json" if args.backend == "subproc" else "results/phase6_batched/rl_batched.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
