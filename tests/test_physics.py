"""Physics sanity checks for sim/physics.py. Each test runs on the CPU and, if present, the GPU.

Run from the repo root:  pytest -v
"""
import numpy as np
import pytest
import warp as wp

import config as cfg
from sim.physics import BatchSim

wp.config.quiet = True
wp.init()
DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
CONTROL_DT = cfg.DT * cfg.SUBSTEPS  # time covered by one BatchSim.step()


@pytest.mark.parametrize("device", DEVICES)
def test_free_fall_matches_analytic(device):
    """Drag off: the ball must follow x = x0 + vx*t, y = y0 + vy*t - g*t^2/2.

    Starts at x = 2 m (opponent side), far from the net and the paddle, and high enough
    (10 m) that it doesn't reach the ground within 1 s. Several throws in one batch.
    """
    v0 = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, -1.0], [-2.0, 5.0]], dtype=np.float32)
    x0 = np.tile([2.0, 10.0], (len(v0), 1)).astype(np.float32)
    sim = BatchSim(len(v0), device=device, drag_cd=0.0)
    sim.reset(x0, v0)

    max_err = 0.0
    for k in range(1, 101):  # 100 control steps = 1.0 s
        sim.step(np.zeros((len(v0), 3)))
        t = k * CONTROL_DT
        expected = x0 + v0 * t + np.array([0.0, -0.5 * cfg.GRAVITY * t**2])
        max_err = max(max_err, np.abs(sim.ball_x() - expected).max())
    # The trapezoid update is exact for constant acceleration; what's left is float32 rounding.
    assert max_err < 1e-3, f"max position error {max_err:.2e} m"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("e", [0.5, 0.64, 0.9])
def test_bounce_height_is_e_squared(device, e):
    """Drag off: drop from rest -> rebound height = e^2 * drop height.

    Why: impact speed is sqrt(2 g h); after the bounce it's e times that; it rises to
    (e v)^2 / (2 g) = e^2 h. Heights are measured to the ball's center minus its radius,
    since contact happens when the center is one radius above the court.
    """
    h_drop = 2.0
    sim = BatchSim(1, device=device, drag_cd=0.0, restitution=e)
    sim.reset([[2.0, h_drop + cfg.BALL_RADIUS]], [[0.0, 0.0]])

    bounced, apex = False, 0.0
    for _ in range(300):  # 3 s: enough for the fall (0.64 s) and the rebound apex
        sim.step(np.zeros((1, 3)))
        y, vy = sim.ball_x()[0, 1], sim.ball_v()[0, 1]
        if vy > 0:
            bounced = True
        if bounced:
            apex = max(apex, y - cfg.BALL_RADIUS)
            if vy < 0:  # past the top of the first rebound
                break
    assert bounced
    # 2% tolerance covers the discrete bounce (ball can sink up to v*DT below the court
    # before it's detected) and sampling the apex every 10 ms.
    assert apex == pytest.approx(e**2 * h_drop, rel=0.02)


@pytest.mark.parametrize("device", DEVICES)
def test_ball_never_passes_through_net(device):
    """Balls launched at the net from below its height, from both sides, must stay on their side.

    Launches are horizontal from below the net top. With no upward speed, a ball can never rise
    above its start height (a bounce only removes energy since e < 1), so it can't legally go
    over. Downward throws are NOT safe: their extra speed can bounce them over the net.
    The "touching" check alone catches any ball that lands within one radius of the net
    (a 2r = 74 mm band), so it only misses balls moving > 74 mm per 1 ms step, i.e. > 74 m/s.
    Speeds go up to 100 m/s (unphysical for pickleball, a stress test) so the crossing check is
    what's tested: disabling it makes this test fail.
    """
    rng = np.random.default_rng(0)
    n = 2048
    side = np.where(np.arange(n) < n // 2, -1.0, 1.0)  # -1: start left of the net, +1: right
    x0 = np.stack([cfg.NET_X + side * rng.uniform(0.3, 3.0, n),
                   rng.uniform(cfg.BALL_RADIUS, cfg.NET_HEIGHT - cfg.BALL_RADIUS, n)], axis=1)
    speed = rng.uniform(5.0, 100.0, n)  # >= 5 m/s so even the farthest ball reaches the net in time
    v0 = np.stack([-side * speed, np.zeros(n)], axis=1)  # horizontal, toward the net

    sim = BatchSim(n, device=device)
    # Park the paddle in the far top corner so it can't touch these low balls.
    sim.reset(x0, v0, pad_x=np.tile([cfg.PADDLE_X_MAX, cfg.PADDLE_Y_MAX], (n, 1)))

    for _ in range(150):  # 1.5 s
        sim.step(np.zeros((n, 3)))
        x = sim.ball_x()[:, 0]
        offset = side * (x - cfg.NET_X)  # distance from the net, positive on the starting side
        assert offset.min() >= cfg.BALL_RADIUS - 1e-4, "a ball got through the net"
    # Not a vacuous pass: every ball hit the net, so its horizontal velocity now points away from it
    # (only the net can reverse vx here; drag slows it and court bounces keep it).
    assert np.all(side * sim.ball_v()[:, 0] > 0)
