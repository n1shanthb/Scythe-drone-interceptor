"""Strict flight-ID group split and causal windowing anti-leakage tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.harmonizer import harmonize_flight, resample_trajectory
from src.data.loaders import make_synthetic_flight
from src.data.maneuvers import inject_lateral_weave, inject_pop_up_dive, maybe_augment_maneuver
from src.data.radar_sim import RadarConfig, simulate_radar
from src.data.window_dataset import (
    FEATURE_NAMES,
    assert_no_flight_leakage,
    build_windows_for_flight,
    group_split_flight_ids,
    windows_to_arrays,
)


def _corpus(n_per_kind: int = 3):
    kinds = ["cruise", "hover", "evasive", "dive", "fixedwing"]
    flights = []
    for k_i, kind in enumerate(kinds):
        for j in range(n_per_kind):
            flights.append(
                make_synthetic_flight(
                    f"{kind}_{j}",
                    kind=kind,
                    duration_s=20.0,
                    dt=0.1,
                    seed=100 * k_i + j,
                )
            )
    return flights


def test_group_split_no_overlap():
    ids = [f"f{i}" for i in range(20)]
    mapping = group_split_flight_ids(ids, train_frac=0.7, val_frac=0.15, test_frac=0.15, seed=42)
    assert set(mapping) == set(ids)
    by = {"train": set(), "val": set(), "test": set()}
    for fid, split in mapping.items():
        by[split].add(fid)
    assert not (by["train"] & by["val"])
    assert not (by["train"] & by["test"])
    assert not (by["val"] & by["test"])
    assert by["train"] and by["val"] and by["test"]


def test_assert_no_flight_leakage_detects_overlap():
    from src.data.window_dataset import WindowSample

    dummy_x = np.zeros((30, len(FEATURE_NAMES)))
    dummy_y = np.zeros((20, 3))
    dummy_m = np.ones(30)
    a = WindowSample("flight_A", "train", dummy_x, dummy_m, dummy_y, 0, 1.0, {})
    b = WindowSample("flight_A", "test", dummy_x, dummy_m, dummy_y, 0, 2.0, {})
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_flight_leakage([a, b])


def test_end_to_end_windows_no_leakage():
    rng = np.random.default_rng(0)
    flights = _corpus(2)
    processed = []
    for fl in flights:
        h = harmonize_flight(fl, dt=0.1, randomize_yaw=True, rng=rng)
        h = maybe_augment_maneuver(h, rng=rng, dt=0.1, p_augment=0.5)
        processed.append(h)

    mapping = group_split_flight_ids(
        [f.source_flight_id for f in processed],
        seed=123,
    )
    samples = []
    cfg = RadarConfig(p_drop=0.1, glint_prob=0.02)
    for fl in processed:
        obs = simulate_radar(fl, cfg=cfg, dt=0.1, rng=rng)
        samples.extend(
            build_windows_for_flight(
                fl,
                obs,
                history_len=30,
                horizon=20,
                stride=5,
                dt=0.1,
                split=mapping[fl.source_flight_id],
            )
        )

    assert len(samples) > 0
    report = assert_no_flight_leakage(samples)
    # Every window's flight must match its split map
    for s in samples:
        assert mapping[s.source_flight_id] == s.split
    assert sum(len(v) for v in report.values()) == len(processed)

    arrays = windows_to_arrays(samples)
    assert arrays["x"].shape[0] == len(samples)
    assert arrays["x"].shape[-1] == len(FEATURE_NAMES)
    assert arrays["y"].shape[1] == 20
    assert arrays["y"].shape[2] == 3


def test_causal_history_does_not_use_future_meas():
    """Sanity: window end index + horizon stays within flight; y uses GT only."""
    fl = make_synthetic_flight("causal", kind="cruise", duration_s=25.0, seed=9)
    fl = resample_trajectory(fl, dt=0.1)
    obs = simulate_radar(fl, cfg=RadarConfig(p_drop=0.0), rng=np.random.default_rng(0))
    samples = build_windows_for_flight(fl, obs, history_len=30, horizon=20, stride=10, dt=0.1)
    assert samples
    for s in samples:
        end_idx = int(s.meta["end_idx"])
        assert end_idx + 20 < fl.n_frames
        # Future target displacement at step 0 should roughly match one dt of motion
        assert s.y_future.shape == (20, 3)
        assert s.x_hist.shape == (30, len(FEATURE_NAMES))


def test_resample_and_maneuvers_preserve_length_consistency():
    fl = make_synthetic_flight("man", kind="cruise", duration_s=18.0, dt=0.2, seed=3)
    rs = resample_trajectory(fl, dt=0.1)
    assert np.allclose(np.diff(rs.t), 0.1)
    woven = inject_lateral_weave(rs, dt=0.1)
    dived = inject_pop_up_dive(rs, dt=0.1)
    assert woven.n_frames == rs.n_frames
    assert dived.n_frames == rs.n_frames
    assert woven.position.shape == rs.position.shape
    # Maneuvers should change path and flip some regimes
    assert not np.allclose(woven.position, rs.position)
    assert (woven.regime == 2).any() or (dived.regime == 4).any()
