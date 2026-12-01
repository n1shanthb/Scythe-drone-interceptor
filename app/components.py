"""Telemetry KPIs and benchmark summary tables for the tactical UI."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.guidance.interceptor_sim import Episode, load_benchmark_bundle


def render_telemetry(episode: Episode, frame_idx: int) -> None:
    """Live episode KPIs for the current scrubber frame."""
    fr = episode.frame(frame_idx)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Range", f"{fr['range_m']:.1f} m")
    c2.metric("Closing", f"{fr['closing_mps']:.1f} m/s")
    c3.metric("Miss (so far)", f"{fr['miss_so_far']:.2f} m")
    c4.metric("Final miss", f"{episode.miss_m:.2f} m")
    status = fr["status"]
    c5.metric("Status", status)
    c6.metric("Infer. latency", f"{episode.inference_latency_ms:.2f} ms")

    st.caption(
        f"t = {fr['t']:.2f} s · reason = {episode.reason} · "
        f"kill R = {episode.kill_radius_m:.1f} m · "
        f"closest @ frame {episode.closest_idx}"
    )


def render_benchmark_tables(artifacts_dir: str | None = None) -> None:
    """Full forecast + engagement tables from Milestone 2/3/4 JSON artifacts."""
    bundle = load_benchmark_bundle(artifacts_dir)
    st.subheader("Forecast models (Milestones 2–3)")
    if bundle["forecast"]:
        df = pd.DataFrame(bundle["forecast"])
        # Nice column order
        cols = [c for c in ["milestone", "model", "ade_m", "fde_m", "regime_acc", "latency_ms"] if c in df.columns]
        st.dataframe(df[cols], use_container_width=True, hide_index=True)
    else:
        st.info("No milestone2/3 metrics found under artifacts/.")

    st.subheader("Engagement grid (Milestone 4)")
    if bundle["engagement"]:
        df2 = pd.DataFrame(bundle["engagement"])
        # Prefer clean radar rows first for the headline table
        if "radar" in df2.columns:
            clean = df2[df2["radar"] == "clean"].copy()
            if len(clean):
                st.markdown("**Clean radar**")
                st.dataframe(
                    clean.sort_values("hit_rate", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )
            harsh = df2[df2["radar"] == "harsh"].copy()
            if len(harsh):
                with st.expander("Harsh radar rows"):
                    st.dataframe(
                        harsh.sort_values("hit_rate", ascending=False),
                        use_container_width=True,
                        hide_index=True,
                    )
        else:
            st.dataframe(df2, use_container_width=True, hide_index=True)
    else:
        st.info("No milestone4_metrics.json found — run `python -m scripts.run_engagements`.")


def sidebar_controls(artifacts_dir: str | None = None) -> dict[str, Any]:
    """Render sidebar selectors and return a config dict for episode caching."""
    from pathlib import Path

    from src.guidance.interceptor_sim import (
        GUIDANCE_OPTIONS,
        REGIME_OPTIONS,
        available_predictor_options,
    )

    st.sidebar.title("Tactical Controls")
    regime = st.sidebar.selectbox("Inbound regime", REGIME_OPTIONS, index=0)
    scenario_id = st.sidebar.number_input("Scenario seed", min_value=0, max_value=9999, value=0, step=1)

    pred_labels = {
        "cv": "CV baseline",
        "ca": "CA baseline",
        "imm_ekf": "IMM-EKF",
        "xgboost": "XGBoost",
        "random_forest": "Random Forest",
        "svm": "RBF-SVM",
        "gru": "Residual GRU (.pt)",
        "tcn": "Causal TCN (.pt)",
        "transformer": "Micro-Transformer (.pt)",
    }
    # Only list predictors that are honestly wired + have artifacts on disk
    options = available_predictor_options(Path(artifacts_dir) if artifacts_dir else None)
    if not options:
        options = ["cv", "ca", "imm_ekf"]
    predictor = st.sidebar.selectbox(
        "Predictor (real weights only)",
        options,
        index=0,
        format_func=lambda k: pred_labels.get(k, k),
        help="Missing .pt/.joblib artifacts are omitted — never silently aliased.",
    )
    guid_labels = {
        "pure_pursuit": "Pure Pursuit",
        "apn": "3D APN",
        "predictive_lead": "Predictive Lead-Point",
    }
    guidance = st.sidebar.selectbox(
        "Guidance law",
        GUIDANCE_OPTIONS,
        index=2,
        format_func=lambda k: guid_labels.get(k, k),
    )
    radar = st.sidebar.radio("Radar preset", ["Clean", "Harsh"], index=0, horizontal=True)
    kill_r = st.sidebar.slider("Kill radius R_kill (m)", 1.0, 15.0, 3.5, 0.5)
    show_uncert = st.sidebar.checkbox(
        "Show prediction uncertainty",
        value=True,
        help="Only draws ±1σ when the selected model exposes calibrated log-std.",
    )
    force = st.sidebar.button("Force re-simulate episode")
    return {
        "regime": regime,
        "seed": int(scenario_id),
        "predictor": predictor,
        "guidance": guidance,
        "radar": radar,
        "kill_radius_m": float(kill_r),
        "show_uncertainty": bool(show_uncert),
        "force": bool(force),
    }
