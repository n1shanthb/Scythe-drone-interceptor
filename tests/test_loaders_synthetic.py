"""Loader / FlightTrajectory basic tests (no network)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loaders import REGIME_LABELS, load_m100_csv, load_uzh_fpv_gt, make_synthetic_flight


def test_synthetic_kinds_have_expected_regimes():
    for kind, expected in [
        ("hover", "hover_loiter"),
        ("cruise", "cruise_approach"),
        ("evasive", "evasive_jink"),
        ("dive", "terminal_dive"),
        ("fixedwing", "fixedwing_glide"),
    ]:
        fl = make_synthetic_flight(f"t_{kind}", kind=kind, duration_s=5.0, seed=0)
        assert fl.n_frames > 10
        assert int(fl.regime[0]) == REGIME_LABELS[expected]


def test_load_m100_from_tiny_fixture(tmp_path: Path):
    # Minimal M100-like CSV
    rows = []
    for flight in (1, 2):
        for i in range(40):
            rows.append(
                {
                    "flight": flight,
                    "time": i * 0.2,
                    "latitude": 40.50 + 0.0001 * i,
                    "longitude": -80.20,
                    "altitude": 50.0 + 0.1 * i,
                    "velocity_north": 2.0,
                    "velocity_east": 1.0,
                    "velocity_down": 0.0,
                }
            )
    path = tmp_path / "flights.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    flights = load_m100_csv(path, origin_lat=40.50, origin_lon=-80.20, origin_alt=50.0)
    assert len(flights) == 2
    assert flights[0].position.shape[1] == 3
    assert flights[0].source == "m100"


def test_load_uzh_gt_txt(tmp_path: Path):
    path = tmp_path / "groundtruth.txt"
    lines = []
    for i in range(50):
        t = i * 0.01
        lines.append(f"{t:.4f} {i*0.1:.4f} 0.0 10.0 0 0 0 1\n")
    path.write_text("".join(lines), encoding="utf-8")
    fl = load_uzh_fpv_gt(path, flight_id="uzh_test")
    assert fl.source == "uzh_fpv"
    assert fl.n_frames == 50
    assert fl.regime[0] == REGIME_LABELS["evasive_jink"]
