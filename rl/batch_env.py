"""Batched SB3 VecEnv: N serve-return episodes in one BatchSim, one Warp kernel launch per step.

Same rules as rl/env.py (the readable 1-env reference; tests/test_rl.py checks they agree).
What changes is where the per-1 ms checks run: env.py copies state to the host after every
physics step (~10 launches + 30 copies per control step, ~700 steps/s); here one kernel thread
runs the SUBSTEPS physics steps, the bounce/hit checks and, after a legal hit, the flight to the
landing point, so the host sees one launch and a few array copies per control step for all N envs.
Rewards, outcomes and auto-reset stay on the host, reusing env.py's functions.
"""
import numpy as np
import warp as wp
from stable_baselines3.common.vec_env import VecEnv

import config as cfg
from rl.env import (ACT_SCALE, ACT_SPACE, EPISODE_STEPS, FLIGHT_STEPS, OBS_SPACE, landing_outcome,
                    landing_reward, make_obs)
from sim.physics import BatchSim, physics_step, sample_serves

# Event codes written by the kernel (wp.constant returns the int, so the host uses them too).
NONE, HIT, VOLLEY, MISS, TIMEOUT = (wp.constant(k) for k in range(5))
SUBSTEPS = wp.constant(cfg.SUBSTEPS)
BOUNCE_Y = wp.constant(cfg.BALL_RADIUS + cfg.RL_BOUNCE_MARGIN)
X_MAX = wp.constant(cfg.PADDLE_X_MAX)
EP_STEPS = wp.constant(EPISODE_STEPS)
FL_STEPS = wp.constant(FLIGHT_STEPS)
NO_LAND_X = wp.constant(-cfg.RL_LAND_ERR_CAP)


@wp.kernel
def rl_step_kernel(ball_x: wp.array(dtype=wp.vec2), ball_v: wp.array(dtype=wp.vec2),
                   pad_x: wp.array(dtype=wp.vec2), pad_angle: wp.array(dtype=float),
                   cmd: wp.array(dtype=wp.vec3), bounced: wp.array(dtype=int),
                   steps: wp.array(dtype=int), drag_cd: float, restitution: float,
                   event: wp.array(dtype=int), land_x: wp.array(dtype=float)):
    """One control step for env i, updating its state in place (no autodiff needed here)."""
    i = wp.tid()
    x = ball_x[i]
    v = ball_v[i]
    p = pad_x[i]
    ang = pad_angle[i]
    c = cmd[i]
    b = bounced[i]
    ev = int(0)
    for _k in range(SUBSTEPS):
        if ev == 0:
            vy_old = v[1]
            x, v, p, ang, hit = physics_step(x, v, p, ang, c, drag_cd, restitution)
            if hit == 1:
                ev = VOLLEY                     # two-bounce rule: the serve must bounce first
                if b == 1:
                    ev = HIT
            else:
                if vy_old < 0.0 and v[1] > 0.0 and x[1] < BOUNCE_Y:   # court bounce
                    if b == 1:
                        ev = MISS               # second bounce on the agent's side
                    b = 1
                if ev == 0 and x[0] > X_MAX:
                    ev = MISS                   # got behind every reachable paddle position

    lx = float(0.0)
    if ev == HIT:
        # Fly the ball out with the paddle still, stopping at its first court bounce. Exit as soon
        # as it lands: a guard flag instead of break would run every flying env all FL_STEPS.
        lx = NO_LAND_X                          # never came down -> scored as long
        zero = wp.vec3(0.0, 0.0, 0.0)
        for _j in range(FL_STEPS):
            vy_old = v[1]
            x, v, p, ang, hit = physics_step(x, v, p, ang, zero, drag_cd, restitution)
            if vy_old < 0.0 and v[1] > 0.0 and x[1] < BOUNCE_Y:
                lx = x[0]
                break

    s = steps[i]
    if ev == 0:
        s = s + 1
        if s >= EP_STEPS:
            ev = TIMEOUT
    ball_x[i] = x
    ball_v[i] = v
    pad_x[i] = p
    pad_angle[i] = ang
    bounced[i] = b
    steps[i] = s
    event[i] = ev
    land_x[i] = lx


class BatchServeEnv(VecEnv):
    def __init__(self, n, device=None, drag_cd=cfg.DRAG_CD_CALIB,
                 restitution=cfg.RESTITUTION_CALIB, seed=None):
        super().__init__(n, OBS_SPACE, ACT_SPACE)
        self.sim = BatchSim(n, device=device, drag_cd=drag_cd, restitution=restitution)
        self.cd, self.e = float(drag_cd), float(restitution)
        dev = self.sim.device
        self.bounced = wp.zeros(n, dtype=int, device=dev)
        self.steps = wp.zeros(n, dtype=int, device=dev)
        self.event = wp.zeros(n, dtype=int, device=dev)
        self.land_x = wp.zeros(n, dtype=float, device=dev)
        self.rng = np.random.default_rng(seed)
        self.actions = None

    # --- state helpers ---
    def _state(self):
        s = self.sim
        return s.ball_x(), s.ball_v(), s.pad_x(), s.pad_angle(), self.bounced.numpy()

    def start_episodes(self, idx, ball_x, ball_v):
        """(Re)start envs `idx` from the given serves: paddle home, flags and counters cleared."""
        bx, bv, px, pa, b = self._state()
        st = self.steps.numpy()
        bx[idx], bv[idx] = ball_x, ball_v
        px[idx], pa[idx] = cfg.PADDLE_START, cfg.PADDLE_START_ANGLE
        b[idx], st[idx] = 0, 0
        for arr, val in zip((*self.sim.cur, self.bounced, self.steps), (bx, bv, px, pa, b, st)):
            arr.assign(val)
        return make_obs(bx, bv, px, pa, b)

    # --- VecEnv API ---
    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs

    def reset(self):
        return self.start_episodes(np.arange(self.num_envs), *sample_serves(self.num_envs, self.rng))

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        cmd = (np.clip(self.actions, -1, 1) * ACT_SCALE).astype(np.float32)
        self.sim.cmd.assign(cmd)
        wp.launch(rl_step_kernel, dim=self.num_envs, device=self.sim.device,
                  inputs=[*self.sim.cur, self.sim.cmd, self.bounced, self.steps, self.cd, self.e],
                  outputs=[self.event, self.land_x])
        bx, bv, px, pa, b = self._state()
        ev, lx = self.event.numpy(), self.land_x.numpy()
        obs = make_obs(bx, bv, px, pa, b)

        # Rewards: same cases as ServeReturnEnv.step.
        reward = -cfg.RL_R_DIST * np.linalg.norm(bx - px, axis=1)   # dense, before contact
        reward[(ev == VOLLEY) | (ev == MISS)] = cfg.RL_R_FAIL
        reward[ev == TIMEOUT] += cfg.RL_R_FAIL
        hit = ev == HIT
        reward[hit] = landing_reward(lx[hit])

        dones = ev != NONE
        infos = [{} for _ in range(self.num_envs)]
        names = {VOLLEY: "volley", MISS: "miss", TIMEOUT: "timeout"}
        idx = np.flatnonzero(dones)
        for i in idx:
            info = infos[i]
            info["terminal_observation"] = obs[i]      # SB3: the obs before auto-reset
            if ev[i] == HIT:
                info.update(outcome=str(landing_outcome(lx[i])), land_x=float(lx[i]),
                            land_err=float(abs(lx[i] - cfg.NET_X / 2)))
            else:
                info["outcome"] = names[ev[i]]
            info["TimeLimit.truncated"] = bool(ev[i] == TIMEOUT)  # PPO bootstraps only these
        if len(idx):
            obs = self.start_episodes(idx, *sample_serves(len(idx), self.rng))
        return obs, reward.astype(np.float32), dones, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * len(list(self._get_indices(indices)))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError("BatchServeEnv has no per-env methods")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(list(self._get_indices(indices)))
