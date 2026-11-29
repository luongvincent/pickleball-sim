"""Checks for the RL env (rl/env.py). CPU only, like the env."""
import numpy as np
import warp as wp
from stable_baselines3.common.env_checker import check_env

import config as cfg
from rl.env import ServeReturnEnv, landing_reward

wp.config.quiet = True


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
