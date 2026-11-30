"""IMM-EKF baseline unit tests."""

from __future__ import annotations

import numpy as np

from src.models.kalman_imm import IMMConfig, IMMFilter, imm_predict_window


def test_imm_tracks_constant_velocity():
    cfg = IMMConfig(dt=0.1, process_noise_q=0.5, sigma_pos_m=0.5)
    imm = IMMFilter(cfg)
    pos0 = np.array([100.0, 20.0, 40.0])
    vel = np.array([-10.0, 1.0, 0.0])
    imm.initialize(pos0, vel)

    rng = np.random.default_rng(0)
    for k in range(1, 40):
        true = pos0 + vel * (k * 0.1)
        z = true + rng.normal(0, 0.5, size=3)
        imm.step(z, dt=0.1)

    est = imm.combined_position()
    true_end = pos0 + vel * 3.9
    assert np.linalg.norm(est - true_end) < 5.0


def test_imm_coasts_through_dropouts():
    cfg = IMMConfig(dt=0.1)
    imm = IMMFilter(cfg)
    imm.initialize(np.array([200.0, 0.0, 50.0]), np.array([-12.0, 0.0, 0.0]))
    # 10 valid then 10 dropouts
    for k in range(10):
        z = np.array([200.0 - 12.0 * k * 0.1, 0.0, 50.0])
        imm.step(z, dt=0.1)
    before = imm.combined_position().copy()
    for _ in range(10):
        imm.step(None, dt=0.1)
    after = imm.combined_position()
    # Should have moved roughly with velocity during coast
    assert after[0] < before[0]
    assert abs(after[1] - before[1]) < 5.0


def test_imm_forecast_shape_and_cv_direction():
    hist = np.zeros((30, 3))
    for i in range(30):
        hist[i] = [i * 1.0, 0.0, 10.0]  # +x motion
    mask = np.ones(30, dtype=bool)
    pred = imm_predict_window(hist, mask, horizon=20, dt=0.1)
    assert pred.shape == (20, 3)
    # Displacements should continue roughly +x
    assert pred[-1, 0] > 0.5


def test_imm_mode_probabilities_sum_to_one():
    imm = IMMFilter(IMMConfig(dt=0.1))
    imm.initialize(np.zeros(3), np.array([5.0, 0.0, 0.0]))
    for k in range(15):
        imm.step(np.array([0.5 * k, 0.0, 0.0]), dt=0.1)
    assert abs(imm.mu.sum() - 1.0) < 1e-6
    assert np.all(imm.mu >= 0)
