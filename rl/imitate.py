"""Phase 7: behavioral cloning (BC) from the PPO expert, then PPO fine-tuning from the clone.

The expert is our own calibrated-sim PPO policy (seed RL_BC_EXPERT_SEED), not human play. Its
deterministic actions on seeded serves are the demos. A clone is a fresh SB3 PPO MlpPolicy whose
action mean is fit to the demos by MSE (value head fit to the demos' discounted returns), so the
same object can be fine-tuned with model.learn().

Run from the repo root:
  python -m rl.imitate bc                                 # -> results/phase7_imitation/bc.json, results/models/bc_*.zip
  python -m rl.imitate finetune --init bc --seed 0        # 1M PPO steps from the clone, eval curve
  python -m rl.imitate finetune --init scratch --seed 0   # same, from a fresh policy
  python -m rl.imitate summary                            # -> results/phase7_imitation/bc_finetune.json
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecMonitor

import config as cfg
from rl.batch_env import BatchServeEnv
from rl.evaluate import eval_serves, evaluate
from rl.train import model_path
from sim.physics import sample_serves

CALIB = (cfg.DRAG_CD_CALIB, cfg.RESTITUTION_CALIB)
INITS = ("bc", "scratch")


def new_ppo(env, seed, **kw):
    """PPO exactly as rl/train.py builds it for the batched backend."""
    return PPO("MlpPolicy", env, n_steps=cfg.RL_BATCH_N_STEPS, seed=seed, device="cpu", **kw)


def bc_path(name, seed):
    return f"results/models/bc_{name}_s{seed}"


def ft_path(init, seed):
    return f"results/models/ppo_ft_{init}_s{seed}"


def rollout(model, ball_x, ball_v, gamma=0.99):
    """Each env's first episode under `model` (deterministic) on the calibrated sim.

    Returns per-step rows in time order: obs (M, 9), act (M, 3) float32, ep (M,) env index, ret (M,)
    discounted return-to-go within the episode; plus outcome per episode.
    """
    n = len(ball_x)
    env = BatchServeEnv(n, device=cfg.RL_BATCH_DEVICE, drag_cd=CALIB[0], restitution=CALIB[1])
    obs = env.start_episodes(np.arange(n), ball_x, ball_v)
    live, outcome = np.ones(n, bool), [None] * n
    rows = []
    while live.any():
        act, _ = model.predict(obs, deterministic=True)
        nxt, rew, dones, infos = env.step(act)
        idx = np.flatnonzero(live)
        rows.append((obs[idx], act[idx], idx, rew[idx]))
        for i in np.flatnonzero(dones & live):
            outcome[i] = infos[i]["outcome"]
        live &= ~dones
        obs = nxt
    g, rets = np.zeros(n), []
    for _, _, idx, rew in reversed(rows):   # return-to-go, episode by episode
        g[idx] = rew + gamma * g[idx]
        rets.append(g[idx].copy())
    return {"obs": np.concatenate([r[0] for r in rows]).astype(np.float32),
            "act": np.concatenate([r[1] for r in rows]).astype(np.float32),
            "ep": np.concatenate([r[2] for r in rows]),
            "ret": np.concatenate(rets[::-1]).astype(np.float32), "outcome": outcome}


def subset(d, mask):
    return {k: d[k][mask] for k in ("obs", "act", "ep", "ret")}


def fit_bc(model, demos, steps=cfg.RL_BC_STEPS, seed=0):
    """Supervised fit of model.policy: MSE on the action mean + MSE of the value head on returns.
    Returns the action-loss history. Sets log_std to RL_BC_LOG_STD afterwards."""
    pol = model.policy
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(pol.parameters(), lr=cfg.RL_BC_LR)
    o, a, g = (torch.as_tensor(demos[k]) for k in ("obs", "act", "ret"))
    pol.set_training_mode(True)
    losses = []
    for _ in range(steps):
        b = torch.as_tensor(rng.integers(len(o), size=cfg.RL_BC_BATCH))
        pi_loss = F.mse_loss(pol.get_distribution(o[b]).distribution.mean, a[b])
        v_loss = F.mse_loss(pol.predict_values(o[b]).squeeze(-1), g[b])
        opt.zero_grad()
        (pi_loss + v_loss).backward()
        opt.step()
        losses.append(pi_loss.item())
    with torch.no_grad():
        pol.log_std.fill_(cfg.RL_BC_LOG_STD)
    return losses


def action_mse(a, b):
    """Per-dimension MSE between two (M, 3) action arrays, plus their mean."""
    per = ((a - b) ** 2).mean(axis=0)
    return {"mean": float(per.mean()), "per_dim_vx_vy_omega": per.tolist()}


def run_bc():
    expert = PPO.load(model_path("calibrated", "batched", cfg.RL_BC_EXPERT_SEED), device="cpu")
    n, h = cfg.RL_DEMO_EPISODES, cfg.RL_DEMO_HELDOUT
    pool = rollout(expert, *sample_serves(n + h, np.random.default_rng(cfg.RL_DEMO_SEED)))
    narrow = rollout(expert, *sample_serves(n, np.random.default_rng(cfg.RL_DEMO_SEED + 1),
                                            cfg.RL_DEMO_NARROW_SPEED, cfg.RL_DEMO_NARROW_ANGLE))
    held = subset(pool, pool["ep"] >= n)   # split by episode: neighbouring steps are near-duplicates
    datasets = {f"full_{k}": subset(pool, pool["ep"] < k) for k in cfg.RL_BC_SIZES}
    datasets[f"narrow_{n}"] = subset(narrow, np.ones(len(narrow["ep"]), bool))

    expert_eval = evaluate(expert, *CALIB)
    mean_action = datasets[f"full_{n}"]["act"].mean(axis=0)
    results = {
        "expert": model_path("calibrated", "batched", cfg.RL_BC_EXPERT_SEED),
        "expert_closed_loop": expert_eval,
        "demo_success_pct": {"pool": 100 * pool["outcome"].count("in") / (n + h),
                             "narrow": 100 * narrow["outcome"].count("in") / n},
        "heldout_episodes": h, "heldout_steps": len(held["obs"]),
        "baseline_mean_action_heldout_mse": action_mse(np.broadcast_to(mean_action, held["act"].shape),
                                                       held["act"]),
        "settings": {k: getattr(cfg, k) for k in ("RL_BC_STEPS", "RL_BC_BATCH", "RL_BC_LR",
                                                  "RL_BC_LOG_STD", "RL_DEMO_NARROW_SPEED",
                                                  "RL_DEMO_NARROW_ANGLE", "RL_EVAL_SERVES")},
        "open_loop": "action MSE vs the expert on held-out expert states (actions in [-1, 1])",
        "on_clone_states": "action MSE vs the expert on the states the clone visits in closed loop",
        "closed_loop": "success % on the 1000 eval serves, calibrated sim (as rl/evaluate.py)",
        "clones": {}}
    print(f"expert {expert_eval}  mean-action baseline MSE "
          f"{results['baseline_mean_action_heldout_mse']['mean']:.4f}")
    for name, d in datasets.items():
        per_seed = []
        for seed in cfg.RL_BC_SEEDS:
            clone = new_ppo(BatchServeEnv(1), seed)
            losses = fit_bc(clone, d, seed=seed)
            clone.save(bc_path(name, seed))
            own = rollout(clone, *eval_serves())
            per_seed.append({
                "seed": seed, "train_loss_first_last": [losses[0], losses[-1]],
                "train_mse": action_mse(clone.predict(d["obs"], deterministic=True)[0], d["act"]),
                "open_loop_mse": action_mse(clone.predict(held["obs"], deterministic=True)[0], held["act"]),
                "on_clone_states_mse": action_mse(own["act"],
                                                  expert.predict(own["obs"], deterministic=True)[0]),
                "closed_loop": evaluate(clone, *CALIB)})
            r = per_seed[-1]
            print(f"{name:12s} s{seed}: open-loop {r['open_loop_mse']['mean']:.4f}  on-clone-states "
                  f"{r['on_clone_states_mse']['mean']:.4f}  success {r['closed_loop']['success_pct']:5.1f}%"
                  f"  {r['closed_loop']['outcomes_pct']}")
        results["clones"][name] = {"episodes": int(len(np.unique(d["ep"]))), "steps": len(d["obs"]),
                                   "per_seed": per_seed}
    with open("results/phase7_imitation/bc.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved results/phase7_imitation/bc.json")


class EvalCurve(BaseCallback):
    """Success on the eval serves at the start, every RL_FT_EVAL_EVERY steps, and at the end."""

    def __init__(self):
        super().__init__()
        self.curve, self.eval_s = [], 0.0

    def log_eval(self):
        t = time.perf_counter()
        r = evaluate(self.model, *CALIB)
        self.eval_s += time.perf_counter() - t
        self.curve.append({"timesteps": int(self.model.num_timesteps),
                           "train_wall_s": time.perf_counter() - self.t0 - self.eval_s,
                           "success_pct": r["success_pct"], "outcomes_pct": r["outcomes_pct"],
                           "mean_land_err_m_in_court": r["mean_land_err_m_in_court"]})
        print(f"  {self.model.num_timesteps:>8d} steps: success {r['success_pct']:5.1f}%  land err "
              f"{r['mean_land_err_m_in_court']}", flush=True)

    def _on_training_start(self):
        self.t0, self.next = time.perf_counter(), cfg.RL_FT_EVAL_EVERY
        self.log_eval()

    def _on_rollout_end(self):
        if self.model.num_timesteps >= self.next:
            self.log_eval()
            self.next += cfg.RL_FT_EVAL_EVERY

    def _on_step(self):
        return True


def run_finetune(init, seed, timesteps, lr):
    venv = VecMonitor(BatchServeEnv(cfg.RL_BATCH_N_ENVS, device=cfg.RL_BATCH_DEVICE,
                                    drag_cd=CALIB[0], restitution=CALIB[1], seed=seed))
    model = new_ppo(venv, seed, learning_rate=lr, verbose=0)
    src = bc_path(f"full_{cfg.RL_FT_BC_EPISODES}", 0) if init == "bc" else None
    if src:
        model.set_parameters(src, device="cpu")   # policy incl. log_std and value head
    cb = EvalCurve()
    model.learn(total_timesteps=timesteps, callback=cb)
    cb.log_eval()                                 # after the last update
    path = ft_path(init, seed) + (f"_lr{lr:g}" if lr != 3e-4 else "")
    model.save(path)
    with open(path + ".json", "w") as f:
        json.dump({"init": init, "init_from": src, "seed": seed, "learning_rate": lr,
                   "timesteps": model.num_timesteps, "curve": cb.curve}, f, indent=2)
    print(f"saved {path}.json")


def steps_to_target(curve):
    """First eval point at or above RL_FT_TARGET_PCT, as (timesteps, train wall s), else (None, None)."""
    for c in curve:
        if c["success_pct"] >= cfg.RL_FT_TARGET_PCT:
            return c["timesteps"], c["train_wall_s"]
    return None, None


def run_summary():
    out = {"target_pct": cfg.RL_FT_TARGET_PCT, "eval_every": cfg.RL_FT_EVAL_EVERY, "seeds": cfg.RL_SEEDS}
    for init in INITS:
        rows = []
        for s in cfg.RL_SEEDS:
            with open(ft_path(init, s) + ".json") as f:
                c = json.load(f)["curve"]
            t, w = steps_to_target(c)
            after = [x["success_pct"] for x in c if t is not None and x["timesteps"] >= t]
            rows.append({"seed": s, "start_pct": c[0]["success_pct"], "final_pct": c[-1]["success_pct"],
                         "min_pct": min(x["success_pct"] for x in c),
                         "start_land_err_m": c[0]["mean_land_err_m_in_court"],
                         "final_land_err_m": c[-1]["mean_land_err_m_in_court"],
                         "steps_to_target": t, "train_wall_s_to_target": w,
                         "min_pct_after_target": min(after) if after else None})
        out[init] = {"per_seed": rows,
                     "final_pct_per_seed": [r["final_pct"] for r in rows],
                     "min_pct_per_seed": [r["min_pct"] for r in rows],
                     "min_pct_after_target_per_seed": [r["min_pct_after_target"] for r in rows],
                     "final_land_err_m_per_seed": [r["final_land_err_m"] for r in rows],
                     "steps_to_target_per_seed": [r["steps_to_target"] for r in rows]}
        print(init, "final", out[init]["final_pct_per_seed"], "min after target", out[init]["min_pct_after_target_per_seed"],
              "steps to target", out[init]["steps_to_target_per_seed"])
    # Never reaching the target ranks as slowest (inf).
    a, b = ([np.inf if t is None else t for t in out[i]["steps_to_target_per_seed"]] for i in INITS)
    test = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact")
    out["steps_to_target_mann_whitney"] = {"u": float(test.statistic), "p_two_sided": float(test.pvalue)}
    print(f"steps to {cfg.RL_FT_TARGET_PCT}%: Mann-Whitney U = {test.statistic:.0f}, p = {test.pvalue:.3f}")
    with open("results/phase7_imitation/bc_finetune.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved results/phase7_imitation/bc_finetune.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bc", "finetune", "summary"])
    ap.add_argument("--init", choices=INITS, default="bc")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=cfg.RL_TIMESTEPS)
    ap.add_argument("--lr", type=float, default=3e-4, help="PPO learning rate (SB3 default 3e-4)")
    ap.add_argument("--threads", type=int, default=None, help="torch threads, for parallel runs")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.cmd == "bc":
        run_bc()
    elif args.cmd == "finetune":
        run_finetune(args.init, args.seed, args.timesteps, args.lr)
    else:
        run_summary()


if __name__ == "__main__":
    main()
