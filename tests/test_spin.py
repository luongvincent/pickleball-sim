"""Spin physics (Phase 8): physics_step_spin / SpinSim in sim/physics.py.

Sign convention: omega > 0 is counter-clockwise in the x-y frame, so for a ball moving +x,
topspin is omega < 0 (and for a ball moving -x, topspin is omega > 0).
"""
import numpy as np
import pytest
import warp as wp

import config as cfg
from sim.physics import BatchSim, SpinSim, friction_impulse, sample_serves

wp.config.quiet = True
wp.init()
DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])


def _launch(speed, angle_deg, n=1):
    a = np.radians(angle_deg)
    x = np.tile([0.3, 0.9], (n, 1)).astype(np.float32)
    v = np.tile([speed * np.cos(a), speed * np.sin(a)], (n, 1)).astype(np.float32)
    return x, v


@pytest.mark.parametrize("device", DEVICES)
def test_no_spin_matches_physics_step(device):
    """Spin terms zeroed -> the same trajectories as the Phase 1-7 physics, paddle included."""
    n = 64
    rng = np.random.default_rng(0)
    bx, bv = sample_serves(n, rng)
    cmd = rng.uniform(-1, 1, (n, 3)).astype(np.float32) * [cfg.PADDLE_MAX_SPEED, cfg.PADDLE_MAX_SPEED,
                                                           cfg.PADDLE_MAX_OMEGA]
    old = BatchSim(n, device=device, drag_cd=cfg.DRAG_CD_CALIB, restitution=cfg.RESTITUTION_CALIB)
    new = SpinSim(n, device=device, lift_k=0.0, court_mu=0.0, paddle_mu=0.0)
    old.reset(bx, bv)
    new.reset(bx, bv, np.zeros(n, np.float32))
    for _ in range(300):
        old.step(cmd)
        new.step(cmd)
        for a, b in ((old.ball_x(), new.ball_x()), (old.ball_v(), new.ball_v()),
                     (old.pad_x(), new.pad_x()), (old.pad_angle(), new.pad_angle())):
            np.testing.assert_allclose(a, b, atol=1e-5)
    assert np.all(new.ball_w() == 0)
    np.testing.assert_array_equal(old.hits.numpy(), new.hits.numpy())


@pytest.mark.parametrize("device", DEVICES)
def test_topspin_lands_shorter_backspin_longer(device):
    sim = SpinSim(3, device=device)
    x, v = _launch(15.0, 16.0, 3)   # a serve-like shot that clears the net
    sim.reset(x, v, np.array([-150.0, 0.0, 150.0], np.float32))
    land = sim.first_bounce_x(4000)
    assert np.all(np.isfinite(land)) and land[0] < land[1] < land[2], land


@pytest.mark.parametrize("device", DEVICES)
def test_bounce_topspin_keeps_more_speed(device):
    """Ball moving +x onto the court: topspin (omega < 0) kicks forward, backspin checks up."""
    sim = SpinSim(2, device=device)
    x = np.array([[3.0, 0.3], [3.0, 0.3]], np.float32)
    v = np.array([[8.0, -5.0], [8.0, -5.0]], np.float32)
    sim.reset(x, v, np.array([-200.0, 200.0], np.float32))
    for _ in range(10):  # 100 ms: the bounce happens in the first ~60 ms
        sim.step(np.zeros((2, 3)))
    vx = sim.ball_v()[:, 0]
    assert np.all(sim.ball_v()[:, 1] > 0), "both should have bounced"
    assert vx[0] > vx[1], vx


@wp.kernel
def _friction_kernel(v: wp.array(dtype=wp.vec2), w: wp.array(dtype=float), jn: wp.array(dtype=float),
                     mu: wp.array(dtype=float), v_out: wp.array(dtype=wp.vec2), w_out: wp.array(dtype=float)):
    i = wp.tid()
    vv, ww = friction_impulse(v[i], w[i], wp.vec2(0.0, 1.0), wp.vec2(0.0, 0.0), jn[i], mu[i])
    v_out[i] = vv
    w_out[i] = ww


def test_friction_never_reverses_slip():
    """Over a grid of states (incl. a rolling ball and ~zero normal impulse): the slip shrinks
    toward 0 but never changes sign, and the outputs stay finite."""
    vx, vy, w, jn, mu = np.meshgrid(np.linspace(-20, 20, 9), [-5.0, 0.0], np.linspace(-300, 300, 9),
                                    [0.0, 1e-6, 5.0], [0.0, 0.4, 2.0], indexing="ij")
    vx, vy, w, jn, mu = (a.ravel().astype(np.float32) for a in (vx, vy, w, jn, mu))
    # include exactly rolling states: slip s = (v . t) - r w with t = (-1, 0) -> -vx - r w = 0
    w = np.concatenate([w, -np.linspace(-20, 20, 9).astype(np.float32) / cfg.BALL_RADIUS])
    vx = np.concatenate([vx, np.linspace(-20, 20, 9).astype(np.float32)])
    vy, jn, mu = (np.concatenate([a, np.full(9, f, np.float32)]) for a, f in ((vy, -5.0), (jn, 5.0), (mu, 0.4)))
    n = len(vx)
    v_in = wp.array(np.stack([vx, vy], 1), dtype=wp.vec2)
    v_out, w_out = wp.zeros(n, dtype=wp.vec2), wp.zeros(n, dtype=float)
    wp.launch(_friction_kernel, dim=n, inputs=[v_in, wp.array(w), wp.array(jn), wp.array(mu)],
              outputs=[v_out, w_out])
    vo, wo = v_out.numpy(), w_out.numpy()
    assert np.all(np.isfinite(vo)) and np.all(np.isfinite(wo))
    s0 = -vx - cfg.BALL_RADIUS * w
    s1 = -vo[:, 0] - cfg.BALL_RADIUS * wo
    bad = ((s0 * s1 < 0) & (np.abs(s1) > 1e-4)) | (np.abs(s1) > np.abs(s0) + 1e-5)
    assert not bad.any(), np.stack([vx, vy, w, jn, mu, s0, s1], 1)[bad][:5]
    assert np.all(np.abs(s1) <= np.abs(s0) + 1e-5)
    np.testing.assert_allclose(vo[:, 1], vy)  # friction is purely tangential


def test_paddle_brush_imparts_spin():
    """A paddle moving along its face (an upward swing) puts topspin on the return; a still
    paddle hit head-on puts none."""
    out = {}
    for name, vy_cmd in (("brush", 1.0), ("still", 0.0)):
        sim = SpinSim(1, device="cpu")
        sim.reset(np.array([[12.3, cfg.PADDLE_START[1]]], np.float32), np.array([[10.0, 0.0]], np.float32),
                  np.zeros(1, np.float32))
        cmd = np.array([[0.0, vy_cmd * cfg.PADDLE_MAX_SPEED, 0.0]], np.float32)
        for _ in range(10):
            sim.step(cmd)
            if sim.hits.numpy()[0]:
                break
        assert sim.hits.numpy()[0] == 1, name
        out[name] = sim.ball_w()[0]
    # Return travels -x, so topspin is omega > 0.
    # "still" still picks up a little spin: the ball drops ~0.07 m/s under gravity before contact.
    assert out["brush"] > 1.0 and abs(out["still"]) < 0.05 * out["brush"], out
