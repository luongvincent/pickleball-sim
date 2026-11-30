"""Checks for the RL envs: rl/env.py (1-env reference, CPU) and rl/batch_env.py (batched)."""
import numpy as np
import pytest
import warp as wp
from stable_baselines3.common.env_checker import check_env

import config as cfg
from rl.batch_env import BatchServeEnv
from rl.env import ServeReturnEnv, landing_reward
from sim.demo import scripted_cmd

wp.config.quiet = True
wp.init()
DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
P = cfg.RL_OBS_POS_SCALE


def _policy(name, obs):
    """Actions from observations only, so both envs get identical actions from identical obs."""
    ball, pad = obs[:, 0:2] / P, obs[:, 4:6] / P
    if name == "zero":       # never reaches the ball -> miss
        return np.zeros((len(obs), 3), np.float32)
    if name == "scripted":   # hits after the bounce, into the net -> flight + landing path
        return scripted_cmd(ball, pad, np.arctan2(obs[:, 7], obs[:, 6])) / cfg.PADDLE_MAX_SPEED * \
            np.array([1, 1, cfg.PADDLE_MAX_SPEED / cfg.PADDLE_MAX_OMEGA], np.float32)
    # "volley": rush the net and track the ball's height -> hit before the bounce
    a = np.zeros((len(obs), 3), np.float32)
    a[:, 0], a[:, 1] = -1.0, np.clip(3 * (ball[:, 1] - pad[:, 1]), -1, 1)
    return a


def _start_from(env, bx, bv):
    """Put a fresh single env on the same serve the batched env just started."""
    env.reset(seed=0)
    env.sim.reset(bx[None], bv[None])
    env._read()
    return env._obs()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("policy", ["zero", "scripted", "volley"])
def test_batch_env_matches_single_env(device, policy):
    """Same serves + same actions -> same rewards, outcomes, landing points, observations.

    Runs 2 episodes per env, so the second one starts from the batched env's auto-reset: that
    catches a reset that forgets to clear the has-bounced flag or the step counter.
    """
    n = 4
    benv = BatchServeEnv(n, device=device, seed=0)
    obs = benv.reset()
    singles = [ServeReturnEnv() for _ in range(n)]
    for k in range(n):
        assert np.allclose(_start_from(singles[k], benv.sim.ball_x()[k], benv.sim.ball_v()[k]), obs[k])
    episodes, outcomes = np.zeros(n, int), set()
    tol = dict(rtol=1e-4, atol=1e-4)  # CPU and GPU kernels may round differently in the last bit
    while episodes.min() < 2:
        actions = _policy(policy, obs)
        obs, rew, dones, infos = benv.step(actions)
        for k in range(n):
            if episodes[k] >= 2:
                continue
            o, r, term, trunc, info = singles[k].step(actions[k])
            assert bool(dones[k]) == (term or trunc)
            assert np.isclose(rew[k], r, **tol)
            if not dones[k]:
                assert np.allclose(obs[k], o, **tol)
                continue
            assert infos[k]["outcome"] == info["outcome"]
            assert infos[k]["TimeLimit.truncated"] == trunc
            assert np.allclose(infos[k]["terminal_observation"], o, **tol)
            if "land_x" in info:
                assert np.isclose(infos[k]["land_x"], info["land_x"], **tol)
            outcomes.add(info["outcome"])
            # The new episode starts clean: paddle home, not bounced.
            assert obs[k, 8] == 0 and np.allclose(obs[k, 4:6], np.array(cfg.PADDLE_START) * P)
            assert np.isclose(np.arctan2(obs[k, 7], obs[k, 6]) % (2 * np.pi), cfg.PADDLE_START_ANGLE)
            episodes[k] += 1
            _start_from(singles[k], benv.sim.ball_x()[k], benv.sim.ball_v()[k])
    assert outcomes == {"zero": {"miss"}, "scripted": {"net"}, "volley": {"volley"}}[policy]


def test_env_passes_sb3_check():
    check_env(ServeReturnEnv())


def test_hit_before_bounce_is_a_volley_failure():
    """Put the paddle face right in the serve's path, above the court, so it's hit in the air."""
    env = ServeReturnEnv()
    env.reset(seed=0)
    # A serve still on its way down, 30 cm in front of a paddle facing the net, 1 m up.
    env.sim.reset([[cfg.PADDLE_X_MIN, 1.0]], [[12.0, 0.0]],
                  pad_x=[[cfg.PADDLE_X_MIN + 0.3, 1.0]], pad_angle=[cfg.PADDLE_START_ANGLE])
    env._read()
    for _ in range(10):  # contact after ~22 ms
        _, reward, terminated, _, info = env.step(np.zeros(3))
        if terminated:
            break
    assert terminated and info["outcome"] == "volley" and reward == cfg.RL_R_FAIL


def test_any_in_court_landing_beats_any_miss_landing():
    """Worst in-court landing (the baseline or the net) must beat the best long or net landing."""
    in_court = [landing_reward(x) for x in np.linspace(0, cfg.NET_X - 1e-3, 50)]
    long_ = [landing_reward(x) for x in np.linspace(-cfg.COURT_LENGTH, -1e-3, 50)]
    net = [landing_reward(x) for x in np.linspace(cfg.NET_X, cfg.COURT_LENGTH, 50)]
    assert min(in_court) > max(long_ + net) > cfg.RL_R_FAIL


def test_reward_order():
    """Hitting into the net must still beat doing nothing (else the agent learns not to touch)."""
    from sim.demo import scripted_cmd  # hits every serve, but into the net
    env = ServeReturnEnv()
    returns = {}
    for name in ("zero", "scripted"):
        env.reset(seed=1)
        total, done = 0.0, False
        while not done:
            a = np.zeros(3)
            if name == "scripted":
                a = scripted_cmd(env.ball_x[None], env.pad_x[None], np.array([env.pad_a]))[0] / env.act_scale
            _, r, term, trunc, info = env.step(a)
            total, done = total + r, term or trunc
        returns[name] = (total, info["outcome"])
    assert returns["zero"][1] == "miss" and returns["scripted"][1] == "net"
    assert returns["scripted"][0] > 0 > returns["zero"][0]
