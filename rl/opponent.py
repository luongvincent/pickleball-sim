"""Scripted rally opponent (Phase 8): serves, and shots aimed at a random depth in the agent's court.

Each shot type (config.RALLY_SHOTS) has a target landing range, launch angles and spins. The launch
speed that reaches a target comes from a table of first-bounce range vs (launch height, angle,
spin, speed), flown once on the spin sim itself (one physics code); the table also records the
ball's height at distances past the hit point, so the opponent can check net clearance and
steepen a shot that wouldn't clear (a low ball near the net gets lifted, like a real player).
Table balls start far behind x = 0, so the net never interferes with the table's free flight;
net and out faults on real shots are what tests/test_opponent.py measures.
"""
import hashlib
import json
import os

import numpy as np

import config as cfg
from sim.physics import SpinSim, sample_serves

SHOT_TYPES = ("drive", "lob", "drop")
TABLE_PATH = "results/phase8_rally/opponent_table.npz"
TABLE_X0 = -50.0          # launch x for table balls: any range < 56 m never reaches the net
TABLE_MAX_STEPS = 6000    # 6 s of 1 ms steps; a high lob lands in ~2.5 s


def _grids():
    heights = np.linspace(*cfg.RALLY_TABLE_HEIGHTS[:2], cfg.RALLY_TABLE_HEIGHTS[2])
    speeds = np.linspace(*cfg.RALLY_TABLE_SPEEDS[:2], cfg.RALLY_TABLE_SPEEDS[2])
    per = {t: (np.linspace(*cfg.RALLY_SHOTS[t]["angle"], cfg.RALLY_TABLE_ANGLES),
               np.linspace(*cfg.RALLY_SHOTS[t]["spin"], cfg.RALLY_TABLE_SPINS)) for t in SHOT_TYPES}
    dx = np.linspace(*cfg.RALLY_TABLE_DX[:2], cfg.RALLY_TABLE_DX[2])
    return heights, speeds, dx, per


def _key():
    """Hash of every config value the table depends on, so a config change rebuilds it."""
    deps = [cfg.RALLY_SHOTS, cfg.RALLY_TABLE_HEIGHTS, cfg.RALLY_TABLE_SPEEDS, cfg.RALLY_TABLE_ANGLES,
            cfg.RALLY_TABLE_SPINS, cfg.RALLY_TABLE_DX, cfg.DRAG_CD_CALIB, cfg.RESTITUTION_CALIB, cfg.SPIN_LIFT_K,
            cfg.SPIN_DECAY_TAU, cfg.COURT_MU, cfg.DT, TABLE_X0]
    return hashlib.sha1(json.dumps(deps, sort_keys=True, default=str).encode()).hexdigest()


def _fly(sim, x0, dx):
    """Fly every ball to its first court bounce. -> (range (n,), height at x0 + dx (n, D));
    NaN where the ball never bounced / never got that far."""
    n = sim.n
    land, y_at = np.full(n, np.nan), np.full((n, len(dx)), np.nan)
    x_old, vy_old = sim.ball_x(), sim.ball_v()[:, 1]
    for _ in range(TABLE_MAX_STEPS):
        sim.step(substeps=1)
        x, v = sim.ball_x(), sim.ball_v()
        live = np.isnan(land)
        for k, d in enumerate(dx):   # linear interpolation of y where the ball crosses x0 + d
            cross = live & (x_old[:, 0] < x0 + d) & (x[:, 0] >= x0 + d)
            f = (x0 + d - x_old[cross, 0]) / (x[cross, 0] - x_old[cross, 0])
            y_at[cross, k] = x_old[cross, 1] + f * (x[cross, 1] - x_old[cross, 1])
        new = live & (vy_old < 0) & (v[:, 1] > 0) & (x[:, 1] < cfg.BALL_RADIUS + cfg.RL_BOUNCE_MARGIN)
        land[new] = x[new, 0]
        x_old, vy_old = x, v[:, 1]
        if not np.isnan(land).any():
            break
    return land - x0, y_at


def build_table(device="cpu"):
    """{'heights', 'speeds', 'dx', <type>: {'angles', 'spins', 'range' (H, A, W, S),
    'y_at' (H, A, W, S, D)}}. range = first-bounce x minus launch x; y_at = height at launch x + dx.
    NaN where undefined. Cached at TABLE_PATH."""
    key = _key()
    if os.path.exists(TABLE_PATH):
        with np.load(TABLE_PATH) as z:
            if str(z["key"]) == key:
                return _unpack(z)
    heights, speeds, dx, per = _grids()
    out = {"key": key, "heights": heights, "speeds": speeds, "dx": dx}
    for t in SHOT_TYPES:
        angles, spins = per[t]
        H, A, W, S = np.meshgrid(heights, np.radians(angles), spins, speeds, indexing="ij")
        n = H.size
        sim = SpinSim(n, device=device)
        sim.reset(np.stack([np.full(n, TABLE_X0), H.ravel()], 1),
                  np.stack([S.ravel() * np.cos(A.ravel()), S.ravel() * np.sin(A.ravel())], 1), W.ravel(),
                  pad_x=np.tile([cfg.PADDLE_X_MAX, cfg.PADDLE_Y_MAX], (n, 1)))
        rng_, y_at = _fly(sim, TABLE_X0, dx)
        out[f"{t}_angles"], out[f"{t}_spins"] = angles, spins
        out[f"{t}_range"], out[f"{t}_y_at"] = rng_.reshape(H.shape), y_at.reshape(*H.shape, len(dx))
    os.makedirs(os.path.dirname(TABLE_PATH), exist_ok=True)
    np.savez(TABLE_PATH, **out)
    return _unpack(out)


def _unpack(z):
    return {"heights": np.asarray(z["heights"]), "speeds": np.asarray(z["speeds"]), "dx": np.asarray(z["dx"]),
            **{t: {k: np.asarray(z[f"{t}_{k}"]) for k in ("angles", "spins", "range", "y_at")} for t in SHOT_TYPES}}


def sample_serve(n, rng):
    """Opponent serves: the Phase 5 serve distribution plus a random spin. -> (x, v, w)."""
    x, v = sample_serves(n, rng)
    return x, v, rng.uniform(*cfg.RALLY_SERVE_SPIN, n).astype(np.float32)


def _plan(table, t, hi, ai, wi, need, net_d, dh):
    """Speed reaching range `need` at grid point (type t, height hi, angle ai, spin wi), and the
    predicted height at the net (net_d past the hit point), shifted by dh for the hit height's
    offset from the grid height."""
    tt, speeds = table[t], table["speeds"]
    r = np.fmax.accumulate(tt["range"][hi, ai, wi])          # monotone in speed, NaNs skipped
    ok = np.isfinite(r)
    speed = np.interp(need, r[ok], speeds[ok])                # clamps to the grid ends
    y_net = np.array([np.interp(net_d, table["dx"], row) for row in tt["y_at"][hi, ai, wi]])
    good = np.isfinite(y_net)
    y = np.interp(speed, speeds[good], y_net[good]) if good.any() else -np.inf
    return speed, y + dh


def sample_shot(pos, rng, table):
    """Opponent shots from hit points pos (n, 2) toward +x. -> (v (n,2), w (n,), kind (n,) int).

    Draw a type, angle, spin and target depth; read the speed from the table. If the shot is
    predicted to clip the net, steepen it: the type's steeper angles first, then the drop and
    lob angle grids. kind is the type whose angles were finally used. If nothing clears, the
    steepest candidate is hit anyway (the opponent may fault).
    """
    n = len(pos)
    v, w = np.zeros((n, 2), np.float32), np.zeros(n, np.float32)
    kind = np.zeros(n, int)
    heights = table["heights"]
    for i in range(n):
        t0 = rng.choice(len(SHOT_TYPES), p=cfg.RALLY_SHOT_P)
        tt = table[SHOT_TYPES[t0]]
        ai, wi = rng.integers(len(tt["angles"])), rng.integers(len(tt["spins"]))
        ja, jw = rng.uniform(-0.5, 0.5, 2)   # jitter within half a grid step
        target = rng.uniform(*cfg.RALLY_SHOTS[SHOT_TYPES[t0]]["target"])
        hi = np.abs(heights - pos[i, 1]).argmin()
        dh = pos[i, 1] - heights[hi]
        need, net_d = target - pos[i, 0], max(cfg.NET_X - pos[i, 0], 0.0)
        # Candidates in order of steepness: this type from the drawn angle up, then drop, then lob.
        cands = [(t0, a) for a in range(ai, len(tt["angles"]))]
        cands += [(SHOT_TYPES.index(t), a) for t in ("drop", "lob") if SHOT_TYPES.index(t) != t0
                  for a in range(len(table[t]["angles"]))]
        for t, a in cands:
            speed, y_net = _plan(table, SHOT_TYPES[t], hi, a, min(wi, len(table[SHOT_TYPES[t]]["spins"]) - 1),
                                 need, net_d, dh)
            if y_net >= cfg.NET_HEIGHT + cfg.RALLY_NET_MARGIN:
                break
        g = table[SHOT_TYPES[t]]
        wj = min(wi, len(g["spins"]) - 1)
        da = (g["angles"][1] - g["angles"][0]) / 2
        dw = (g["spins"][1] - g["spins"][0]) / 2
        angle = np.radians(g["angles"][a] + ja * 2 * da * (t == t0))  # no jitter on a fallback angle
        w[i] = g["spins"][wj] + jw * 2 * dw
        v[i] = speed * np.cos(angle), speed * np.sin(angle)
        kind[i] = t
    return v, w, kind
