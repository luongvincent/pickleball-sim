"""Rally env (Phase 8, rl/rally_env.py): agent vs the scripted opponent, batched in Warp."""
import numpy as np
import warp as wp

import config as cfg
from rl.env import landing_reward
from rl.opponent import sample_serve
from rl.rally_env import INCOMING, OPP_BOUNCED, OUTGOING, RallyEnv

wp.config.quiet = True
wp.init()
ZERO = np.zeros((1, 3), np.float32)


def _env(seed=0):
    return RallyEnv(1, device="cpu", rngs=[np.random.default_rng(seed)])


def _run(env, max_steps=2000, until=None):
    """Zero actions until done (or until(env) is true). -> list of (obs, reward, done, info)."""
    out = []
    for _ in range(max_steps):
        obs, r, d, info = env.step(ZERO)
        out.append((obs, r[0], d[0], info[0]))
        if d[0] or (until and until(env)):
            break
    return out


def test_obs_shape_and_dtype():
    env = RallyEnv(3, device="cpu", seed=0)
    obs = env.reset()
    assert obs.shape == (3, 12) and obs.dtype == np.float32
    obs, r, d, infos = env.step(np.zeros((3, 3), np.float32))
    assert obs.shape == (3, 12) and r.shape == (3,) and d.shape == (3,) and len(infos) == 3


def test_zero_policy_misses_serve():
    env = _env()
    env.reset()
    *_, (obs, r, d, info) = _run(env)
    assert d and info["outcome"] == "miss" and r == cfg.RL_R_FAIL and info["returns"] == 0


def test_landed_return_triggers_opponent_shot():
    env = _env()
    env.reset()
    env.set_state([0], phase=OUTGOING, ball_x=[[8.0, 1.0]], ball_v=[[-9.0, 3.0]], ball_w=[0.0])
    steps = _run(env, until=lambda e: e.phase.numpy()[0] == INCOMING)
    # The ball was put in flight by set_state, not hit, so no landing reward (it's paid at the hit).
    assert not any(s[1] > 0 for s in steps) and not any(s[2] for s in steps)
    assert env.sim.ball_v()[0, 0] > 0
    assert steps[-1][0][0, 11] == 1.0  # volley_ok after a legal return
    assert env.returns[0] == 1


def _volley_setup(env, pad_x, ball_x, volley_ok):
    env.reset()
    env.set_state([0], phase=INCOMING, bounced=[0], volley_ok=[volley_ok], ball_x=[[ball_x, 1.0]],
                  ball_v=[[8.0, 0.0]], ball_w=[0.0], pad_x=[[pad_x, 1.0]], pad_angle=[np.pi])


def test_first_return_volley_is_fault_second_is_legal():
    env = _env()
    _volley_setup(env, 11.3, 11.0, 0)
    *_, (_, r, d, info) = _run(env, 10)
    assert d and info["outcome"] == "volley" and r == cfg.RL_R_FAIL
    _volley_setup(env, 11.3, 11.0, 1)
    _run(env, 10, until=lambda e: e.phase.numpy()[0] == OUTGOING)
    assert env.phase.numpy()[0] == OUTGOING


def test_kitchen_volley_is_fault():
    env = _env()
    _volley_setup(env, 8.0, 7.6, 1)
    *_, (_, r, d, info) = _run(env, 10)
    assert d and info["outcome"] == "kitchen_volley" and r == cfg.RL_R_FAIL


def test_return_into_net_is_fault():
    env = _env()
    env.reset()
    env.set_state([0], phase=OUTGOING, ball_x=[[7.5, 0.5]], ball_v=[[-8.0, 0.0]], ball_w=[0.0])
    *_, (_, r, d, info) = _run(env, 300)
    assert d and info["outcome"] == "net" and info["land_x"] >= cfg.NET_X
    assert r == 0.0 and info["returns"] == 0   # landing reward is paid at the hit, not here


def test_cap_truncates():
    env = _env()
    env.reset()
    env.set_state([0], phase=OUTGOING, ball_x=[[8.0, 1.0]], ball_v=[[-9.0, 3.0]], ball_w=[0.0],
                  returns=[cfg.RALLY_MAX_RETURNS - 1])
    *_, (_, r, d, info) = _run(env, 300)
    assert d and info["outcome"] == "cap" and info["TimeLimit.truncated"]
    assert info["returns"] == cfg.RALLY_MAX_RETURNS


def test_rally_autoreset_clears_state():
    env = _env(7)
    env.reset()
    env.set_state([0], volley_ok=[1], returns=[3], steps=[50])
    _run(env)                                        # zero policy: the serve is missed
    replay = np.random.default_rng(7)
    sample_serve(1, replay)                          # first serve
    _, _, w2 = sample_serve(1, replay)               # the auto-reset serve
    assert env.phase.numpy()[0] == INCOMING and env.returns[0] == 0
    assert env.volley_ok.numpy()[0] == 0 and env.bounced.numpy()[0] == 0 and env.steps.numpy()[0] == 0
    assert np.isclose(env.sim.ball_w()[0], w2[0])
    assert env.faced[0] == [-1]


def test_one_event_per_step():
    """The return lands and reaches its apex inside one 10 ms step: the opponent must hit on a
    later step, and exactly once."""
    env = _env()
    env.reset()
    env.set_state([0], phase=OUTGOING, ball_x=[[3.0, cfg.BALL_RADIUS + 0.0005]], ball_v=[[-5.0, -0.1]],
                  ball_w=[0.0])
    _, r, d, _ = env.step(ZERO)
    assert not d[0] and env.phase.numpy()[0] == OPP_BOUNCED and env.returns[0] == 1
    for _ in range(5):
        env.step(ZERO)
    assert env.phase.numpy()[0] == INCOMING and len(env.faced[0]) == 2


def test_evaluate_rally_smoke():
    from stable_baselines3 import PPO
    from rl.evaluate_rally import KINDS, evaluate_rally
    model = PPO("MlpPolicy", RallyEnv(1, device="cpu", seed=0), n_steps=128, seed=0, device="cpu")
    r = evaluate_rally(model, n=20)
    for k in ("mean_returns", "cap_pct", "outcomes_pct", "return_success_pct_by_kind", "opp_fault_pct"):
        assert k in r
    assert 0 <= r["cap_pct"] <= 100 and 0 <= r["opp_fault_pct"] <= 100
    assert set(r["return_success_pct_by_kind"]) == set(KINDS)
    assert abs(sum(r["outcomes_pct"].values()) - 100) < 1e-6


def test_landing_reward_paid_at_hit():
    """The return's landing reward is paid on the step the agent hits (predicted by flying a copy
    of the ball with the same physics), not ~100 steps later when it lands; the real landing
    pays nothing more. Delayed, the reward is invisible to PPO's GAE (it learned to net every ball)."""
    env = _env()
    env.reset()
    env.set_state([0], phase=INCOMING, bounced=[1], volley_ok=[0], ball_x=[[11.0, 1.0]],
                  ball_v=[[8.0, 0.0]], ball_w=[0.0], pad_x=[[11.3, 1.0]], pad_angle=[np.pi])
    steps = _run(env, 600)

    rewards = np.array([s[1] for s in steps])
    info = steps[-1][3]
    assert steps[-1][2] and "land_x" in info
    big = np.flatnonzero(np.abs(rewards) > 0.05)
    assert len(big) == 1 and big[0] < 5, rewards[:10]          # paid within the first steps: at the hit
    assert np.isclose(rewards[big[0]], landing_reward(info["land_x"]), atol=0.01)
    assert rewards[-1] == 0.0                                  # nothing at the real landing
