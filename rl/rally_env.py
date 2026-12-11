"""Batched rally env (Phase 8): the agent vs the scripted opponent, with ball spin.

The opponent serves; the agent returns; when the return lands in, the opponent hits it back at
the apex after its bounce (rl/opponent.py), and so on until a fault or RALLY_MAX_RETURNS returns.
Unlike rl/batch_env.py the ball's flight after the agent's hit is NOT frozen: it flies as normal
control steps while the agent keeps moving.

One kernel thread per env runs SUBSTEPS 1 ms physics steps (physics_step_spin) and the rally rules,
stopping at the first event that needs the host (a landing, the opponent's hit point, a fault).
The host scores events, samples opponent shots and auto-resets, as in rl/batch_env.py.

Rules: two-bounce (the serve and the opponent's third shot must bounce; the agent may volley from
its second hit on), no volleys with the paddle in the kitchen, a second bounce on the agent's side
is a miss. The opponent always lets the ball bounce.

Observation (12): rl/env.py's 9, spin * SPIN_OBS_SCALE, incoming flag (ball heading to the agent),
volley_ok flag (the agent has made a legal return, so volleys are legal outside the kitchen).
"""
import gymnasium as gym
import numpy as np
import warp as wp
from stable_baselines3.common.vec_env import VecEnv

import config as cfg
from rl.env import ACT_SCALE, ACT_SPACE, EPISODE_STEPS, landing_outcome, landing_reward, make_obs
from rl.opponent import build_table, sample_serve, sample_shot
from sim.physics import SpinSim, physics_step_spin

RALLY_OBS_SPACE = gym.spaces.Box(-np.inf, np.inf, (12,), np.float32)
INCOMING, OUTGOING, OPP_BOUNCED = (wp.constant(k) for k in range(3))
(NONE, VOLLEY, KITCHEN_VOLLEY, MISS, OPP_FAULT, LANDED, DOUBLE_HIT, APEX, TIMEOUT,
 FLIGHT_TIMEOUT) = (wp.constant(k) for k in range(10))
SUBSTEPS = wp.constant(cfg.SUBSTEPS)
BOUNCE_Y = wp.constant(cfg.BALL_RADIUS + cfg.RL_BOUNCE_MARGIN)
X_MAX = wp.constant(cfg.PADDLE_X_MAX)
NET_X = wp.constant(cfg.NET_X)
COURT_END = wp.constant(cfg.COURT_LENGTH)
KITCHEN_X = wp.constant(cfg.NET_X + cfg.KITCHEN)
EP_STEPS = wp.constant(EPISODE_STEPS)
FL_STEPS = wp.constant(cfg.RALLY_FLIGHT_STEPS)
NO_LAND_X = wp.constant(-cfg.RL_LAND_ERR_CAP)
PARK = wp.constant(wp.vec2(cfg.PADDLE_X_MAX, cfg.PADDLE_Y_MAX))   # paddle out of reach during the lookahead
LOOK_STEPS = wp.constant(cfg.RALLY_FLIGHT_STEPS * cfg.SUBSTEPS)
FAULTS = {VOLLEY: "volley", KITCHEN_VOLLEY: "kitchen_volley", MISS: "miss", TIMEOUT: "timeout",
          DOUBLE_HIT: "double_hit"}


@wp.func
def predict_landing(x: wp.vec2, v: wp.vec2, w: float, drag_cd: float, restitution: float, lift_k: float,
                    court_mu: float, paddle_mu: float, pad_x_min: float):
    """First-bounce x of a copy of the ball, flown with the same physics and the paddle parked out
    of reach. The sim is deterministic, so this is where the real ball lands unless the paddle
    touches it again (a double hit, which is a fault anyway). NO_LAND_X if it never comes down."""
    lx = NO_LAND_X
    zero = wp.vec3(0.0, 0.0, 0.0)
    for _j in range(LOOK_STEPS):
        vy_old = v[1]
        x, v, w, pp, aa, hh = physics_step_spin(x, v, w, PARK, 0.0, zero, drag_cd, restitution, lift_k,
                                                court_mu, paddle_mu, pad_x_min)
        if vy_old < 0.0 and v[1] > 0.0 and x[1] < BOUNCE_Y:
            lx = x[0]
            break
    return lx


@wp.kernel
def rally_step_kernel(ball_x: wp.array(dtype=wp.vec2), ball_v: wp.array(dtype=wp.vec2),
                      ball_w: wp.array(dtype=float), pad_x: wp.array(dtype=wp.vec2),
                      pad_angle: wp.array(dtype=float), cmd: wp.array(dtype=wp.vec3),
                      phase: wp.array(dtype=int), bounced: wp.array(dtype=int),
                      volley_ok: wp.array(dtype=int), steps: wp.array(dtype=int),
                      drag_cd: float, restitution: float, lift_k: float, court_mu: float,
                      paddle_mu: float, pad_x_min: float,
                      event: wp.array(dtype=int), land_x: wp.array(dtype=float),
                      hit_flag: wp.array(dtype=int), land_pred: wp.array(dtype=float)):
    """One control step for env i. Phase changes that need no host work (the agent's legal hit,
    a return landing in) happen here; the step stops at the first event. On a legal hit,
    hit_flag/land_pred report where the return will land, so the host can pay the landing reward
    now: paid ~1 s later at the real landing, it is invisible to PPO's GAE (gamma*lambda)^100."""
    i = wp.tid()
    x = ball_x[i]
    v = ball_v[i]
    w = ball_w[i]
    p = pad_x[i]
    ang = pad_angle[i]
    c = cmd[i]
    ph = phase[i]
    b = bounced[i]
    s = steps[i]
    ev = int(0)
    lx = float(0.0)
    hf = int(0)
    lp = float(0.0)
    for _k in range(SUBSTEPS):
        if ev == 0:
            vy_old = v[1]
            x, v, w, p, ang, hit = physics_step_spin(x, v, w, p, ang, c, drag_cd, restitution, lift_k,
                                                     court_mu, paddle_mu, pad_x_min)
            bounce = vy_old < 0.0 and v[1] > 0.0 and x[1] < BOUNCE_Y
            if ph == INCOMING:
                if hit == 1:
                    if b == 1:
                        ph = OUTGOING           # legal hit after the bounce
                        s = 0
                        hf = 1
                    elif volley_ok[i] == 0:
                        ev = VOLLEY             # two-bounce rule
                    elif p[0] < KITCHEN_X:
                        ev = KITCHEN_VOLLEY
                    else:
                        ph = OUTGOING           # legal volley
                        s = 0
                        hf = 1
                    if hf == 1:
                        lp = predict_landing(x, v, w, drag_cd, restitution, lift_k, court_mu,
                                             paddle_mu, pad_x_min)
                elif bounce:
                    if b == 1:
                        ev = MISS               # second bounce on the agent's side
                    elif x[0] < NET_X or x[0] >= COURT_END:
                        ev = OPP_FAULT          # opponent's shot into the net / long
                    else:
                        b = 1
                elif x[0] > X_MAX:
                    if b == 1:
                        ev = MISS
                    else:
                        ev = OPP_FAULT          # flew past the baseline without bouncing: long
            elif ph == OUTGOING:
                if hit == 1:
                    ev = DOUBLE_HIT
                elif bounce:
                    lx = x[0]
                    ev = LANDED
                    if x[0] >= 0.0 and x[0] < NET_X:
                        ph = OPP_BOUNCED
            else:                               # OPP_BOUNCED: the opponent hits at the apex
                if vy_old > 0.0 and v[1] <= 0.0:
                    ev = APEX
    s = s + 1
    if ev == 0:
        if ph == INCOMING and s >= EP_STEPS:
            ev = TIMEOUT
        elif ph != INCOMING and s >= FL_STEPS:
            ev = FLIGHT_TIMEOUT
    ball_x[i] = x
    ball_v[i] = v
    ball_w[i] = w
    pad_x[i] = p
    pad_angle[i] = ang
    phase[i] = ph
    bounced[i] = b
    steps[i] = s
    event[i] = ev
    land_x[i] = lx
    hit_flag[i] = hf
    land_pred[i] = lp


class RallyEnv(VecEnv):
    def __init__(self, n, device=None, drag_cd=cfg.DRAG_CD_CALIB, restitution=cfg.RESTITUTION_CALIB,
                 seed=None, rngs=None):
        super().__init__(n, RALLY_OBS_SPACE, ACT_SPACE)
        self.sim = SpinSim(n, device=device, drag_cd=drag_cd, restitution=restitution,
                           pad_x_min=cfg.NET_X + cfg.RALLY_PAD_NET_GAP)
        dev = self.sim.device
        self.phase, self.bounced, self.volley_ok, self.steps, self.event = (
            wp.zeros(n, dtype=int, device=dev) for _ in range(5))
        self.land_x, self.land_pred = (wp.zeros(n, dtype=float, device=dev) for _ in range(2))
        self.hit_flag = wp.zeros(n, dtype=int, device=dev)
        self._seed_rngs(seed, rngs)
        self.table = build_table()
        self.returns = np.zeros(n, int)
        self.faced = [[] for _ in range(n)]       # kinds of the shots the agent faced (serve = -1)
        self.returned = [[] for _ in range(n)]    # kinds of the shots it returned in
        self.actions = None

    def _seed_rngs(self, seed, rngs):
        if rngs is not None:
            assert len(rngs) == self.num_envs
            self.rngs = list(rngs)
        else:
            ss = np.random.SeedSequence(seed)
            self.rngs = [np.random.default_rng(s) for s in ss.spawn(self.num_envs)]

    # --- state ---
    def _arrays(self):
        s = self.sim
        return {"ball_x": s.cur[0], "ball_v": s.cur[1], "ball_w": s.w, "pad_x": s.cur[2],
                "pad_angle": s.cur[3], "phase": self.phase, "bounced": self.bounced,
                "volley_ok": self.volley_ok, "steps": self.steps}

    def set_state(self, idx, **fields):
        """Overwrite per-env fields for envs idx (tests / scripted setups). `returns` is host-side."""
        arrs = self._arrays()
        for k, val in fields.items():
            if k == "returns":
                self.returns[idx] = val
                continue
            a = arrs[k].numpy()
            a[idx] = val
            arrs[k].assign(a)

    def _obs(self):
        s = self.sim
        o = make_obs(s.ball_x(), s.ball_v(), s.pad_x(), s.pad_angle(), self.bounced.numpy())
        extra = np.stack([s.ball_w() * cfg.SPIN_OBS_SCALE, self.phase.numpy() == INCOMING,
                          self.volley_ok.numpy()], 1).astype(np.float32)
        return np.concatenate([o, extra], 1)

    def start_rallies(self, idx):
        """New rallies in envs idx: a serve from each env's own rng, paddle home, counters cleared."""
        x, v, w = (np.concatenate(z) for z in zip(*(sample_serve(1, self.rngs[i]) for i in idx)))
        new = {"ball_x": x, "ball_v": v, "ball_w": w,
               "pad_x": np.tile(cfg.PADDLE_START, (len(idx), 1)), "pad_angle": cfg.PADDLE_START_ANGLE,
               "phase": INCOMING, "bounced": 0, "volley_ok": 0, "steps": 0}
        self.set_state(idx, **new)
        self.returns[idx] = 0
        for i in idx:
            self.faced[i], self.returned[i] = [-1], []

    # --- VecEnv API ---
    def seed(self, seed=None):
        self._seed_rngs(seed, None)
        return [seed] * self.num_envs

    def reset(self):
        self.start_rallies(np.arange(self.num_envs))
        return self._obs()

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        n = self.num_envs
        incoming_before = self.phase.numpy() == INCOMING
        self.sim.cmd.assign((np.clip(self.actions, -1, 1) * ACT_SCALE).astype(np.float32))
        wp.launch(rally_step_kernel, dim=n, device=self.sim.device,
                  inputs=[self.sim.cur[0], self.sim.cur[1], self.sim.w, self.sim.cur[2], self.sim.cur[3],
                          self.sim.cmd, self.phase, self.bounced, self.volley_ok, self.steps,
                          *self.sim.params],
                  outputs=[self.event, self.land_x, self.hit_flag, self.land_pred])
        ev, lx = self.event.numpy(), self.land_x.numpy()
        bx, px = self.sim.ball_x(), self.sim.pad_x()

        # Dense shaping while a ball is coming at the agent: pull the paddle toward it.
        reward = np.where(incoming_before, -cfg.RL_R_DIST * np.linalg.norm(bx - px, axis=1), 0.0)
        hit = self.hit_flag.numpy() == 1
        reward[hit] += landing_reward(self.land_pred.numpy()[hit])   # the return's reward, paid at contact
        dones = np.zeros(n, bool)
        infos = [{} for _ in range(n)]
        apex, landed_in = [], []
        for i in np.flatnonzero(ev != NONE):
            e, info = ev[i], infos[i]
            if e in FAULTS:
                reward[i] = cfg.RL_R_FAIL
                info["outcome"] = FAULTS[e]
                info["TimeLimit.truncated"] = bool(e == TIMEOUT)   # as rl/batch_env.py
                dones[i] = True
            elif e == OPP_FAULT:
                reward[i] = 0.0
                info["outcome"] = "opp_fault"
                self.faced[i].pop()               # a fault, not a shot the agent faced
                dones[i] = True
            elif e in (LANDED, FLIGHT_TIMEOUT):
                x_land = float(lx[i]) if e == LANDED else -cfg.RL_LAND_ERR_CAP   # reward was paid at the hit
                out = str(landing_outcome(x_land))
                info["land_x"] = x_land
                if out == "in":
                    self.returns[i] += 1
                    self.returned[i].append(self.faced[i][-1])
                    landed_in.append(i)
                    if self.returns[i] >= cfg.RALLY_MAX_RETURNS:
                        info.update(outcome="cap", **{"TimeLimit.truncated": True})
                        dones[i] = True
                else:
                    info.update(outcome=out, **{"TimeLimit.truncated": False})
                    dones[i] = True
            elif e == APEX:
                apex.append(i)
        if landed_in:
            self.set_state(landed_in, volley_ok=1)
        if apex:
            v, w, kind = zip(*(sample_shot(bx[i:i + 1], self.rngs[i], self.table) for i in apex))
            self.set_state(apex, ball_v=np.concatenate(v), ball_w=np.concatenate(w), phase=INCOMING,
                           bounced=0, steps=0)
            for i, k in zip(apex, kind):
                self.faced[i].append(int(k[0]))

        obs = self._obs()
        done_idx = np.flatnonzero(dones)
        for i in done_idx:
            infos[i].update(terminal_observation=obs[i], returns=int(self.returns[i]),
                            faced_kinds=list(self.faced[i]), returned_kinds=list(self.returned[i]))
        if len(done_idx):
            self.start_rallies(done_idx)
            obs = self._obs()
        return obs, reward.astype(np.float32), dones, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * len(list(self._get_indices(indices)))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError("RallyEnv has no per-env methods")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(list(self._get_indices(indices)))
