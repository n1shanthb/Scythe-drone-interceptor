"""Smoke tests for Milestone 5 UI data layer (no Streamlit server required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.radar_plots import engagement_dome_3d, ppi_and_altitude
from src.guidance.interceptor_sim import (
    GUIDANCE_OPTIONS,
    PREDICTOR_OPTIONS,
    REGIME_OPTIONS,
    Episode,
    build_inbound_scenario,
    get_or_cache_episode,
    load_benchmark_bundle,
    run_episode,
)

ROOT = Path(__file__).resolve().parents[1]


def test_regimes_and_options_nonempty():
    assert len(REGIME_OPTIONS) == 5
    assert "cv" in PREDICTOR_OPTIONS
    assert "predictive_lead" in GUIDANCE_OPTIONS


@pytest.mark.parametrize("regime", REGIME_OPTIONS)
def test_build_inbound_scenario_shapes(regime):
    path = build_inbound_scenario(regime, seed=1, duration_s=10.0)
    assert path.ndim == 2 and path.shape[1] == 3
    assert len(path) > 20
    # Should generally move closer to origin over time
    assert np.linalg.norm(path[-1]) < np.linalg.norm(path[0]) + 50.0


def test_run_episode_and_frame_slice():
    ep = run_episode(
        regime="Cruise_Approach",
        predictor="cv",
        guidance="pure_pursuit",
        radar="Clean",
        kill_radius_m=3.5,
        seed=0,
        artifacts_dir=ROOT / "artifacts",
        config_path=ROOT / "configs" / "default.yaml",
    )
    assert isinstance(ep, Episode)
    assert ep.n_frames > 5
    assert ep.target_true.shape == (ep.n_frames, 3)
    assert ep.radar_obs.shape == (ep.n_frames, 3)
    assert ep.interceptor.shape == (ep.n_frames, 3)
    assert ep.predicted.shape[0] == ep.n_frames
    assert ep.predicted.shape[-1] == 3
    fr = ep.frame(0)
    assert fr["range_m"] > 0
    fr2 = ep.frame(ep.n_frames + 50)  # clamp
    assert fr2["idx"] == ep.n_frames - 1


def test_episode_cache_roundtrip(tmp_path: Path):
    kwargs = dict(
        regime="Evasive_Jink",
        predictor="ca",
        guidance="apn",
        radar="Harsh",
        kill_radius_m=4.0,
        seed=2,
        cache_dir=tmp_path,
        artifacts_dir=ROOT / "artifacts",
        config_path=ROOT / "configs" / "default.yaml",
    )
    ep1 = get_or_cache_episode(**kwargs, force=True)
    files = list(tmp_path.glob("ep_*.npz"))
    assert len(files) == 1
    ep2 = get_or_cache_episode(**kwargs, force=False)
    assert ep2.n_frames == ep1.n_frames
    assert np.allclose(ep2.interceptor, ep1.interceptor)
    assert ep2.hit == ep1.hit


def test_plotly_figures_build():
    ep = run_episode(
        regime="Terminal_Dive",
        predictor="cv",
        guidance="predictive_lead",
        radar="Clean",
        seed=3,
        artifacts_dir=ROOT / "artifacts",
        config_path=ROOT / "configs" / "default.yaml",
    )
    fig3 = engagement_dome_3d(ep, frame_idx=min(10, ep.n_frames - 1), animate=True)
    fig2 = ppi_and_altitude(ep, frame_idx=min(10, ep.n_frames - 1))
    assert len(fig3.data) >= 4
    assert fig3.frames is not None and len(fig3.frames) >= 2
    menus = list(fig3.layout.updatemenus or [])
    assert len(menus) >= 1
    assert getattr(menus[0], "type", None) == "buttons" or (
        isinstance(menus[0], dict) and menus[0].get("type") == "buttons"
    )
    assert len(fig2.data) >= 2


def test_seq_predictor_has_real_std():
    ep = run_episode(
        regime="Cruise_Approach",
        predictor="gru",
        guidance="pure_pursuit",
        radar="Clean",
        seed=1,
        artifacts_dir=ROOT / "artifacts",
        config_path=ROOT / "configs" / "default.yaml",
    )
    assert ep.meta.get("predictor") == "gru"
    assert ep.has_uncertainty
    assert ep.predicted_std is not None
    assert ep.predicted_std.shape == ep.predicted.shape


def test_benchmark_bundle_loads():
    bundle = load_benchmark_bundle(ROOT / "artifacts")
    # Artifacts from M2–M4 should exist in this repo
    assert "forecast" in bundle and "engagement" in bundle
    if (ROOT / "artifacts" / "milestone2_metrics.json").exists():
        assert len(bundle["forecast"]) >= 4
    if (ROOT / "artifacts" / "milestone4_metrics.json").exists():
        assert len(bundle["engagement"]) >= 1
