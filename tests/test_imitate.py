"""Checks for Phase 7 (rl/imitate.py): demo rollouts, the BC fit, and the cloned policy's actions."""
import numpy as np
import warp as wp

import config as cfg
from rl.batch_env import BatchServeEnv
from rl.imitate import fit_bc, new_ppo, rollout, subset
from sim.physics import sample_serves

wp.config.quiet = True
wp.init()


class _Scripted:
    """Stand-in expert: a fixed smooth function of the observation, in [-1, 1]."""
    def predict(self, obs, deterministic=True):
        return np.tanh(obs[:, :3] * 2).astype(np.float32), None


def _demos(n=4):
    return rollout(_Scripted(), *sample_serves(n, np.random.default_rng(0)))


def test_demo_shapes_and_split():
    d = _demos()
    m = len(d["obs"])
    assert d["obs"].shape == (m, 9) and d["obs"].dtype == np.float32
    assert d["act"].shape == (m, 3) and d["act"].dtype == np.float32
    assert d["ret"].shape == (m,) and set(d["ep"]) == {0, 1, 2, 3} and None not in d["outcome"]
    train, held = subset(d, d["ep"] < 3), subset(d, d["ep"] >= 3)
    assert len(train["obs"]) + len(held["obs"]) == m
    assert not set(train["ep"]) & set(held["ep"])   # split by episode, no shared episode


def test_bc_loss_drops_and_clone_actions_in_range():
    d = _demos()
    clone = new_ppo(BatchServeEnv(1), seed=0)
    losses = fit_bc(clone, d, steps=300)
    assert np.mean(losses[-20:]) < 0.2 * np.mean(losses[:20])
    assert np.allclose(clone.policy.log_std.detach().numpy(), cfg.RL_BC_LOG_STD)
    act, _ = clone.predict(d["obs"], deterministic=False)   # stochastic actions are clipped too
    assert act.shape == (len(d["obs"]), 3) and np.all(np.abs(act) <= 1)
