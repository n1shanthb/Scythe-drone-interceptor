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
    # Official AirLab column naming: position_x=lon, position_y=lat, position_z=MSL
    rows = []
    for flight in (1, 2):
        for i in range(40):
            rows.append(
                {
                    "flight": flight,
                    "time": i * 0.2,
                    "position_x": -80.20,
                    "position_y": 40.50 + 0.0001 * i,
                    "position_z": 50.0 + 0.1 * i,
                    "velocity_x": 1.0,
                    "velocity_y": 2.0,
                    "velocity_z": 0.0,
                    "altitude": 25,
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


def test_load_uzh_leica_log(tmp_path: Path):
    from src.data.loaders import parse_uzh_leica_text

    lines = []
    for i in range(40):
        ts = f"2018-10-29 14:37:{11 + i // 60:02d}.{(631 + i * 50) % 1000:03d}"
        x, y, z = 7.7 + 0.05 * i, 0.4 - 0.02 * i, -0.75
        lines.append(
            f"3,{ts},%R1Q,2082,8:10000,1,{ts},%R1P,0,8:0,{x},{y},{z},0,0,0,0\n"
        )
    text = "".join(lines)
    arr = parse_uzh_leica_text(text)
    assert len(arr) == 40
    path = tmp_path / "leica.txt"
    path.write_text(text, encoding="utf-8")
    fl = load_uzh_fpv_gt(path, flight_id="uzh_leica_test")
    assert fl.n_frames == 40
    assert fl.source == "uzh_fpv"
