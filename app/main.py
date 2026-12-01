"""Milestone 5 — Local tactical Streamlit + Plotly UI.

Run:
  E:\\Drone intercept\\.venv\\Scripts\\python.exe -m streamlit run app/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components import render_benchmark_tables, render_telemetry, sidebar_controls
from app.radar_plots import engagement_dome_3d, empty_figure, ppi_and_altitude
from src.guidance.interceptor_sim import get_or_cache_episode

st.set_page_config(
    page_title="Drone Intercept — Tactical UI",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Incoming Drone Intercept — Tactical Display")
st.caption(
    "Real model weights · Plotly go.Frame playback (~15 FPS) · 3D craft markers · honest uncertainty"
)

controls = sidebar_controls(artifacts_dir=ROOT / "artifacts")

# --- Cached episode (recompute only when controls change or force) ---
cache_token = (
    controls["regime"],
    controls["seed"],
    controls["predictor"],
    controls["guidance"],
    controls["radar"],
    controls["kill_radius_m"],
)
if (
    "episode" not in st.session_state
    or st.session_state.get("cache_token") != cache_token
    or controls["force"]
):
    with st.spinner(f"Simulating with real predictor «{controls['predictor']}»…"):
        st.session_state.episode = get_or_cache_episode(
            regime=controls["regime"],
            predictor=controls["predictor"],
            guidance=controls["guidance"],
            radar=controls["radar"],
            kill_radius_m=controls["kill_radius_m"],
            seed=controls["seed"],
            force=controls["force"],
            artifacts_dir=ROOT / "artifacts",
            config_path=ROOT / "configs" / "default.yaml",
            cache_dir=ROOT / "artifacts" / "episodes",
        )
    st.session_state.cache_token = cache_token
    st.session_state.frame_idx = 0

ep = st.session_state.episode
n = max(ep.n_frames - 1, 0)

# Scrubber for telemetry + 2D views only (3D uses native Plotly Play/Pause)
st.markdown("### Playback")
st.caption(
    "3D dome uses Plotly Play / Pause + slider (no Streamlit reruns). "
    "Frame scrubber below drives telemetry KPIs and the 2D PPI / altitude panel."
)
frame_idx = st.slider(
    "Frame / time scrubber (telemetry + 2D)",
    min_value=0,
    max_value=max(n, 1),
    value=min(st.session_state.get("frame_idx", 0), max(n, 1)),
    help="Slices cached arrays — no re-simulation.",
)
st.session_state.frame_idx = frame_idx

render_telemetry(ep, st.session_state.frame_idx)

# --- 3D Engagement Dome (full width, native animation) ---
st.markdown("### 3D Engagement Dome")
try:
    fig3d = engagement_dome_3d(
        ep,
        st.session_state.frame_idx,
        show_uncertainty=controls["show_uncertainty"],
        animate=True,
    )
    st.plotly_chart(fig3d, use_container_width=True, config={"displayModeBar": True})
except Exception as exc:  # noqa: BLE001
    st.error(f"3D plot failed: {exc}")
    st.plotly_chart(empty_figure(str(exc)), use_container_width=True)

if controls["show_uncertainty"] and not ep.has_uncertainty:
    st.caption(
        "Uncertainty overlay hidden — selected predictor has no calibrated σ "
        "(available on Residual GRU / Causal TCN / Micro-Transformer)."
    )

# --- 2D PPI + altitude cleanly below 3D ---
st.markdown("### PPI Radar + Altitude Profile")
try:
    fig2d = ppi_and_altitude(ep, st.session_state.frame_idx)
    st.plotly_chart(fig2d, use_container_width=True)
except Exception as exc:  # noqa: BLE001
    st.error(f"2D plot failed: {exc}")
    st.plotly_chart(empty_figure(str(exc)), use_container_width=True)

st.divider()
st.markdown("### Benchmark summary")
render_benchmark_tables(ROOT / "artifacts")

st.sidebar.markdown("---")
wired = ep.meta.get("predictor", controls["predictor"])
st.sidebar.caption(
    f"Wired predictor: **{wired}** · frames={ep.n_frames} · "
    f"latency={ep.inference_latency_ms:.2f} ms · "
    f"σ={'yes' if ep.has_uncertainty else 'n/a'} · "
    f"{ep.meta.get('guidance')}/{ep.meta.get('radar')}"
)
