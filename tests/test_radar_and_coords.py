"""Coordinate invertibility and radar dropout / noise integrity tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.loaders import make_synthetic_flight
from src.data.radar_sim import RadarConfig, simulate_markov_dropouts, simulate_radar
from src.utils.coords import (
    enu_to_spherical,
    geodetic_to_enu,
    rotate_yaw,
    spherical_to_enu,
    target_body_frame,
)
from src.utils.io import load_yaml, set_seed


def test_load_default_yaml():
    cfg = load_yaml("configs/default.yaml")
    assert cfg["frames"]["dt"] == 0.1
    assert cfg["window"]["history_len"] == 30


def test_geodetic_to_enu_origin_is_zero():
    e, n, u = geodetic_to_enu(40.5, -80.2, 100.0, 40.5, -80.2, 100.0)
    assert abs(float(e)) < 1e-6
    assert abs(float(n)) < 1e-6
    assert abs(float(u)) < 1e-6


def test_spherical_enu_roundtrip():
    rng = np.random.default_rng(0)
    east = rng.uniform(-500, 500, 50)
    north = rng.uniform(-500, 500, 50)
    up = rng.uniform(10, 120, 50)
    r, az, el = enu_to_spherical(east, north, up)
    e2, n2, u2 = spherical_to_enu(r, az, el)
    np.testing.assert_allclose(e2, east, atol=1e-8)
    np.testing.assert_allclose(n2, north, atol=1e-8)
    np.testing.assert_allclose(u2, up, atol=1e-8)


def test_rotate_yaw_360_identity():
    e = np.array([1.0, 2.0, -3.0])
    n = np.array([4.0, -1.0, 0.5])
    e2, n2 = rotate_yaw(e, n, 2.0 * np.pi)
    np.testing.assert_allclose(e2, e, atol=1e-10)
    np.testing.assert_allclose(n2, n, atol=1e-10)


def test_target_body_frame_origin_and_heading():
    # Straight eastward motion: last position becomes origin, +X along velocity
    t = np.linspace(0, 1, 11)
    pos = np.column_stack([10.0 + 5.0 * t, np.zeros_like(t), np.full_like(t, 20.0)])
    vel = np.array([5.0, 0.0, 0.0])
    local, R, yaw = target_body_frame(pos, vel)
    np.testing.assert_allclose(local[-1], np.zeros(3), atol=1e-10)
    # Horizontal displacement should lie mostly on +X body
    assert local[0, 0] < 0  # earlier points are behind
    assert abs(local[0, 1]) < 1e-8


def test_markov_dropouts_are_contiguous_bursts():
    rng = np.random.default_rng(7)
    mask = simulate_markov_dropouts(
        500,
        p_drop=0.15,
        p_recover=0.4,
        min_burst_frames=3,
        max_burst_frames=12,
        rng=rng,
    )
    assert mask.dtype == bool
    assert 0.5 < mask.mean() < 1.0  # some but not all dropped
    # Every False run should be length >= 1; check at least one burst >= 3
    drops = ~mask
    if drops.any():
        # measure run lengths of False
        padded = np.concatenate([[False], drops, [False]])
        starts = np.where(padded[1:] & ~padded[:-1])[0]
        ends = np.where(~padded[1:] & padded[:-1])[0]
        lengths = ends - starts
        assert lengths.max() >= 3


def test_radar_sim_mask_and_nan_integrity():
    set_seed(42)
    flight = make_synthetic_flight("radar_test", kind="evasive", duration_s=15.0, seed=1)
    cfg = RadarConfig(p_drop=0.2, p_recover=0.35, min_burst_frames=3, max_burst_frames=10)
    obs = simulate_radar(flight, cfg=cfg, dt=0.1, rng=np.random.default_rng(1))

    assert obs.position_true.shape == flight.position.shape
    assert obs.mask.shape == (flight.n_frames,)
    assert np.all(np.isfinite(obs.position_true))

    # Dropped ticks must be NaN in measurements; valid ticks finite
    assert np.all(np.isnan(obs.position_meas[~obs.mask]))
    assert np.all(np.isfinite(obs.position_meas[obs.mask]))
    assert np.all(np.isnan(obs.range_m[~obs.mask]))
    assert np.all(np.isfinite(obs.range_m[obs.mask]))

    # time_since_hit is 0 on hits and increasing during gaps
    assert np.all(obs.time_since_hit[obs.mask] == 0.0)
    if (~obs.mask).any():
        assert np.all(obs.time_since_hit[~obs.mask] > 0.0)


def test_radar_noise_increases_error_vs_truth():
    flight = make_synthetic_flight("noise_test", kind="cruise", duration_s=12.0, seed=2)
    quiet = RadarConfig(
        sigma_r_m=0.1,
        sigma_theta_deg=0.05,
        sigma_phi_deg=0.05,
        glint_prob=0.0,
        p_drop=0.0,
    )
    noisy = RadarConfig(
        sigma_r_m=5.0,
        sigma_theta_deg=1.5,
        sigma_phi_deg=1.5,
        glint_prob=0.05,
        p_drop=0.0,
    )
    obs_q = simulate_radar(flight, cfg=quiet, rng=np.random.default_rng(0))
    obs_n = simulate_radar(flight, cfg=noisy, rng=np.random.default_rng(0))
    err_q = np.linalg.norm(obs_q.position_meas - flight.position, axis=1).mean()
    err_n = np.linalg.norm(obs_n.position_meas - flight.position, axis=1).mean()
    assert err_n > err_q
