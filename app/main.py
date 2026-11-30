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
st.caption("Pre-computed engagement playback · 3D dome · PPI radar · Milestone 2–4 benchmarks")

controls = sidebar_controls()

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
    with st.spinner("Simulating / loading cached engagement episode…"):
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
    st.session_state.playing = False

ep = st.session_state.episode
n = max(ep.n_frames - 1, 0)

# --- Playback controls ---
st.markdown("### Playback")
b1, b2, b3, b4, scrub = st.columns([1, 1, 1, 1, 6])
with b1:
    if st.button("⏮ Reset", use_container_width=True):
        st.session_state.frame_idx = 0
        st.session_state.playing = False
with b2:
    if st.button("⏯ Play/Pause", use_container_width=True):
        st.session_state.playing = not st.session_state.get("playing", False)
with b3:
    if st.button("Step ▷", use_container_width=True):
        st.session_state.playing = False
        st.session_state.frame_idx = min(st.session_state.get("frame_idx", 0) + 1, n)
with b4:
    if st.button("Step ◁", use_container_width=True):
        st.session_state.playing = False
        st.session_state.frame_idx = max(st.session_state.get("frame_idx", 0) - 1, 0)

frame_idx = st.session_state.get("frame_idx", 0)
with scrub:
    frame_idx = st.slider(
        "Frame / time scrubber",
        min_value=0,
        max_value=max(n, 1),
        value=min(frame_idx, max(n, 1)),
        help="Dragging only slices cached arrays — no re-simulation.",
    )
    st.session_state.frame_idx = frame_idx

# Auto-advance while playing (Streamlit re-run)
if st.session_state.get("playing", False):
    nxt = frame_idx + 2  # ~skip for snappier playback on rerun
    if nxt >= n:
        st.session_state.playing = False
        st.session_state.frame_idx = n
    else:
        st.session_state.frame_idx = nxt
        st.rerun()

render_telemetry(ep, st.session_state.frame_idx)

left, right = st.columns([1.15, 1.0])
with left:
    try:
        fig3d = engagement_dome_3d(
            ep,
            st.session_state.frame_idx,
            show_uncertainty=controls["show_uncertainty"],
        )
        st.plotly_chart(fig3d, use_container_width=True)
    except Exception as exc:  # noqa: BLE001
        st.error(f"3D plot failed: {exc}")
        st.plotly_chart(empty_figure(str(exc)), use_container_width=True)

with right:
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
st.sidebar.caption(
    f"Cached under artifacts/episodes/ · frames={ep.n_frames} · "
    f"meta={ep.meta.get('guidance')}/{ep.meta.get('predictor')}/{ep.meta.get('radar')}"
)
