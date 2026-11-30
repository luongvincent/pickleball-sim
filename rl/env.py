"""Gymnasium env: return one serve with the paddle. Wraps sim/physics.py BatchSim with n = 1.

This is the readable reference. rl/batch_env.py runs the same rules for N envs in one Warp kernel
(tests/test_rl.py checks the two agree); use it for training.

Observation (9): ball x, y, vx, vy, paddle x, y, cos/sin of face angle, has-bounced flag.
  The flag makes the state Markov: the same ball position can be legal (after the bounce) or a
  volley (before it).
Action (3): paddle (vx, vy, omega) in [-1, 1], scaled to PADDLE_MAX_SPEED / PADDLE_MAX_OMEGA.

Each control step runs SUBSTEPS physics steps one at a time, checking after each 1 ms step:
  - paddle contact: `hits` went up. Before the court bounce -> volley (fail). After -> legal hit.
  - court bounce: vy flipped - to + with the ball near the court and no paddle contact.
Checking every 1 ms (not every 10 ms) matters: the ball is lowest at its bounce, which is also
where a distance-chasing paddle meets it, so bounce and hit often fall in the same 10 ms.
"""
import gymnasium as gym
import numpy as np

import config as cfg
from sim.physics import BatchSim, sample_serves

CONTROL_DT = cfg.DT * cfg.SUBSTEPS
# Integer step counts: summing 0.01 s in floats may not hit 3.0 exactly, so two envs counting
# time differently could time out one step apart.
EPISODE_STEPS = round(cfg.RL_EPISODE_TIME / CONTROL_DT)
FLIGHT_STEPS = round(cfg.RL_FLIGHT_TIME / cfg.DT)
ACT_SCALE = np.array([cfg.PADDLE_MAX_SPEED, cfg.PADDLE_MAX_SPEED, cfg.PADDLE_MAX_OMEGA], np.float32)
OBS_SPACE = gym.spaces.Box(-np.inf, np.inf, (9,), np.float32)
ACT_SPACE = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)


def landing_reward(land_x):
    """Terminal reward for a legal hit that first bounces at x = land_x (scalar or array).

    The bonus is paid only for landing IN the opponent's half. A first version paid it for any
    ball past the net, so a ball 2 m long scored ~1.45 vs ~1.7-2.0 in court, and one PPO run
    settled on hitting every return long.
    """
    land_x = np.asarray(land_x)
    in_court = (0 <= land_x) & (land_x < cfg.NET_X)
    err = np.minimum(np.abs(land_x - cfg.NET_X / 2), cfg.RL_LAND_ERR_CAP)
    return cfg.RL_R_HIT + cfg.RL_R_NET_CLEAR * in_court - cfg.RL_R_LAND * err


def landing_outcome(land_x):
    """'in', 'long', or 'net' (scalar or array). A net hit drops the ball on the agent's side
    (NET_E = 0.1), so land_x >= NET_X means it didn't get over."""
    land_x = np.asarray(land_x)
    return np.where(land_x < 0, "long", np.where(land_x < cfg.NET_X, "in", "net"))


def make_obs(ball_x, ball_v, pad_x, pad_a, bounced):
    """Batched observation: arrays with a leading env axis -> (N, 9) float32."""
    p, v = cfg.RL_OBS_POS_SCALE, cfg.RL_OBS_VEL_SCALE
    return np.concatenate([ball_x * p, ball_v * v, pad_x * p, np.cos(pad_a)[:, None],
                           np.sin(pad_a)[:, None], np.asarray(bounced, np.float32)[:, None]],
                          axis=1).astype(np.float32)


class ServeReturnEnv(gym.Env):
    def __init__(self, drag_cd=cfg.DRAG_CD_CALIB, restitution=cfg.RESTITUTION_CALIB):
        self.sim = BatchSim(1, device="cpu", drag_cd=drag_cd, restitution=restitution)
        self.observation_space, self.action_space = OBS_SPACE, ACT_SPACE
        self.act_scale = ACT_SCALE

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset(*sample_serves(1, self.np_random))
        self.bounced = False
        self.steps = 0
        self._read()
        return self._obs(), {}

    def step(self, action):
        self.sim.cmd.assign((np.clip(action, -1, 1)[None] * self.act_scale).astype(np.float32))
        for _ in range(cfg.SUBSTEPS):
            event = self._substep()
            if event == "hit":
                return self._finish_flight()
            if event is not None:
                self._read()
                return self._obs(), cfg.RL_R_FAIL, True, False, {"outcome": event}
        self._read()
        self.steps += 1
        # Dense shaping before contact: pull the paddle toward the ball.
        reward = -cfg.RL_R_DIST * float(np.linalg.norm(self.ball_x - self.pad_x))
        truncated = self.steps >= EPISODE_STEPS
        info = {"outcome": "timeout"} if truncated else {}
        return self._obs(), reward + (cfg.RL_R_FAIL if truncated else 0.0), False, truncated, info

    def _substep(self):
        """One 1 ms physics step. Returns 'hit', 'volley', 'miss' or None."""
        vy_old, hits_old = self.ball_v[1], self.hits
        self.sim.step(substeps=1)
        self._read_ball()
        if self.hits > hits_old:
            return "hit" if self.bounced else "volley"
        if vy_old < 0 < self.ball_v[1] and self.ball_x[1] < cfg.BALL_RADIUS + cfg.RL_BOUNCE_MARGIN:
            if self.bounced:
                return "miss"  # second bounce on the agent's side
            self.bounced = True
        if self.ball_x[0] > cfg.PADDLE_X_MAX:
            return "miss"      # got behind every reachable paddle position
        return None

    def _finish_flight(self):
        """After a legal hit: fly the ball (paddle still) to its first court bounce, then score it."""
        self.sim.cmd.zero_()
        land_x = None
        for _ in range(FLIGHT_STEPS):
            vy_old = self.ball_v[1]
            self.sim.step(substeps=1)
            self._read_ball()
            if vy_old < 0 < self.ball_v[1] and self.ball_x[1] < cfg.BALL_RADIUS + cfg.RL_BOUNCE_MARGIN:
                land_x = float(self.ball_x[0])
                break
        if land_x is None:  # never came down (shouldn't happen at these speeds); score as long
            land_x = -cfg.RL_LAND_ERR_CAP
        self._read()
        return self._obs(), float(landing_reward(land_x)), True, False, {
            "outcome": str(landing_outcome(land_x)), "land_x": land_x,
            "land_err": abs(land_x - cfg.NET_X / 2)}

    def _read_ball(self):  # every 1 ms: only what the event checks need
        self.ball_x, self.ball_v = self.sim.ball_x()[0], self.sim.ball_v()[0]
        self.hits = int(self.sim.hits.numpy()[0])

    def _read(self):
        self._read_ball()
        self.pad_x, self.pad_a = self.sim.pad_x()[0], self.sim.pad_angle()[0]

    def _obs(self):
        return make_obs(self.ball_x[None], self.ball_v[None], self.pad_x[None],
                        np.array([self.pad_a]), [self.bounced])[0]
