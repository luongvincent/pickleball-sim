"""Calibration check: Warp's autodiff gradient must match a finite-difference gradient.

If this holds, any failure to fit is the optimizer's fault, not wrong gradients. (Recovering the
true Cd/e end to end takes ~2 min, so that's left to `python -m calibration.calibrate`.)
"""
import numpy as np
import pytest
import warp as wp

import config as cfg
from calibration.calibrate import TrajectorySim, start_state_guess
from tracking.make_synthetic import simulate_reality


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else []))
def test_tape_gradient_matches_finite_difference(device):
    track = simulate_reality()[:230]  # first ~0.95 s: includes the first bounce (~0.8 s)
    sim = TrajectorySim([track], device)
    theta = np.array([cfg.DRAG_CD_INIT, cfg.RESTITUTION_INIT] + start_state_guess(track))
    theta[2:4] += 0.02  # move away from the optimum so gradients aren't ~0
    _, g = sim.loss_and_grad(theta)
    h = 1e-3
    for j in range(6):  # Cd, e, x0, y0, vx0, vy0
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        fd = (sim.loss_and_grad(tp)[0] - sim.loss_and_grad(tm)[0]) / (2 * h)
        assert g[j] == pytest.approx(fd, rel=0.02), f"param {j}: tape {g[j]:.4e} vs fd {fd:.4e}"
