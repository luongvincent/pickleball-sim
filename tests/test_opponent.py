"""Scripted opponent (Phase 8, rl/opponent.py): shots aimed at a target depth in the agent's court."""
import numpy as np
import pytest
import warp as wp

import config as cfg
from rl.opponent import SHOT_TYPES, build_table, sample_serve, sample_shot
from sim.physics import SpinSim

wp.config.quiet = True
wp.init()
IN_LO, IN_HI = cfg.NET_X, cfg.COURT_LENGTH


@pytest.fixture(scope="module")
def table():
    return build_table()


def _land(pos, v, w):
    """First-bounce x of each shot on the real spin sim (net included), paddle parked out of reach."""
    n = len(pos)
    sim = SpinSim(n)
    sim.reset(pos, v, w, pad_x=np.tile([cfg.PADDLE_X_MAX, cfg.PADDLE_Y_MAX], (n, 1)))
    return sim.first_bounce_x(6000)


def _hit_points(n, rng, x, h):
    return np.stack([rng.uniform(*x, n), rng.uniform(*h, n)], 1).astype(np.float32)


def test_shot_shapes_and_finite(table):
    pos = _hit_points(500, np.random.default_rng(0), (0.5, 6.0), (0.3, 2.0))
    v, w, kind = sample_shot(pos, np.random.default_rng(1), table)
    assert v.shape == (500, 2) and v.dtype == np.float32 and w.shape == (500,) and w.dtype == np.float32
    assert np.all(np.isfinite(v)) and np.all(np.isfinite(w)) and np.all(v[:, 0] > 0)
    assert set(np.unique(kind)) <= {0, 1, 2} and len(SHOT_TYPES) == 3


def test_serve_has_spin_in_range():
    x, v, w = sample_serve(200, np.random.default_rng(0))
    assert x.shape == v.shape == (200, 2) and w.shape == (200,)
    assert w.min() >= cfg.RALLY_SERVE_SPIN[0] and w.max() <= cfg.RALLY_SERVE_SPIN[1]


def test_opponent_in_rate(table):
    rng = np.random.default_rng(2)
    pos = _hit_points(2000, rng, (0.5, 6.0), (0.3, 2.0))
    v, w, kind = sample_shot(pos, rng, table)
    land = _land(pos, v, w)
    ok = (land >= IN_LO) & (land < IN_HI)
    per_kind = {SHOT_TYPES[k]: ok[kind == k].mean() for k in range(3)}
    print(f"in-rate {ok.mean():.3f}  per type {per_kind}")
    assert ok.mean() >= 0.95, per_kind
    assert all(r >= 0.90 for r in per_kind.values()), per_kind


@pytest.mark.parametrize("x", [-1.0, 6.5])
@pytest.mark.parametrize("h", [0.2, 3.0])
def test_opponent_in_rate_extremes(table, x, h):
    rng = np.random.default_rng(3)
    pos = np.tile([x, h], (200, 1)).astype(np.float32)
    v, w, kind = sample_shot(pos, rng, table)
    assert np.all(np.isfinite(v)) and np.all(np.isfinite(w))
    land = _land(pos, v, w)
    rate = ((land >= IN_LO) & (land < IN_HI)).mean()
    print(f"hit at x={x}, h={h}: in-rate {rate:.3f}")
    if (x, h) == (6.5, 0.2):
        return  # 0.2 m high, 0.2 m from the net: clearing it needs ~73 deg, steeper than any shot type
    assert rate >= 0.80


def test_drop_lands_short_drive_lands_deep(table):
    rng = np.random.default_rng(4)
    pos = _hit_points(600, rng, (0.5, 6.0), (0.3, 2.0))
    v, w, kind = sample_shot(pos, rng, table)
    land = _land(pos, v, w)
    drop, drive = SHOT_TYPES.index("drop"), SHOT_TYPES.index("drive")
    assert np.nanmedian(land[kind == drop]) < cfg.NET_X + cfg.KITCHEN + 0.6
    assert np.nanmedian(land[kind == drive]) > cfg.COURT_LENGTH - 2.5
