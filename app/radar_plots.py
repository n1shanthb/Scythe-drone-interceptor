"""Plotly 3D engagement dome, 2D PPI radar, and altitude profile views."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.guidance.interceptor_sim import Episode


def _sphere_mesh(radius: float, n: int = 18) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


def engagement_dome_3d(
    episode: Episode,
    frame_idx: int,
    *,
    show_uncertainty: bool = True,
) -> go.Figure:
    """3D Scatter3d engagement dome with true/radar/pred/interceptor paths."""
    fr = episode.frame(frame_idx)
    fig = go.Figure()

    # Protected dome (wireframe-ish surface, translucent)
    xs, ys, zs = _sphere_mesh(episode.protected_dome_m, n=16)
    fig.add_trace(
        go.Surface(
            x=xs,
            y=ys,
            z=zs,
            opacity=0.12,
            colorscale=[[0, "#4a7c59"], [1, "#4a7c59"]],
            showscale=False,
            name="Protected dome",
            hoverinfo="skip",
        )
    )

    # Defended origin
    fig.add_trace(
        go.Scatter3d(
            x=[0.0],
            y=[0.0],
            z=[0.0],
            mode="markers",
            marker=dict(size=6, color="#c45c26", symbol="diamond"),
            name="Defended asset",
        )
    )

    # True target track
    tt = fr["target_true"]
    fig.add_trace(
        go.Scatter3d(
            x=tt[:, 0],
            y=tt[:, 1],
            z=tt[:, 2],
            mode="lines",
            line=dict(color="#1f77b4", width=4),
            name="True target",
        )
    )

    # Radar detections (valid only)
    obs = fr["radar_obs"]
    valid = fr["radar_valid"]
    if valid.any():
        fig.add_trace(
            go.Scatter3d(
                x=obs[valid, 0],
                y=obs[valid, 1],
                z=obs[valid, 2],
                mode="markers",
                marker=dict(size=3, color="#f0c14b", opacity=0.85),
                name="Radar detections",
            )
        )
    # Dropout gaps as faint polyline through held samples when invalid
    if (~valid).any() and len(obs) > 1:
        fig.add_trace(
            go.Scatter3d(
                x=obs[~valid, 0],
                y=obs[~valid, 1],
                z=obs[~valid, 2],
                mode="markers",
                marker=dict(size=2, color="#888888", opacity=0.35, symbol="x"),
                name="Dropout holds",
            )
        )

    # Predicted future path from current frame
    pred = fr["predicted_now"]
    fig.add_trace(
        go.Scatter3d(
            x=pred[:, 0],
            y=pred[:, 1],
            z=pred[:, 2],
            mode="lines+markers",
            line=dict(color="#9467bd", width=3, dash="dot"),
            marker=dict(size=2, color="#9467bd"),
            name="Predicted path",
        )
    )
    if show_uncertainty and len(pred) >= 2:
        # Simple lateral uncertainty cone from path curvature / range
        spread = np.linspace(2.0, 12.0, len(pred))
        fig.add_trace(
            go.Scatter3d(
                x=pred[:, 0],
                y=pred[:, 1] + spread,
                z=pred[:, 2],
                mode="lines",
                line=dict(color="rgba(148,103,189,0.35)", width=1),
                name="Uncertainty +",
                showlegend=True,
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=pred[:, 0],
                y=pred[:, 1] - spread,
                z=pred[:, 2],
                mode="lines",
                line=dict(color="rgba(148,103,189,0.35)", width=1),
                name="Uncertainty −",
                showlegend=False,
            )
        )

    # Interceptor path
    ip = fr["interceptor"]
    fig.add_trace(
        go.Scatter3d(
            x=ip[:, 0],
            y=ip[:, 1],
            z=ip[:, 2],
            mode="lines",
            line=dict(color="#d62728", width=5),
            name="Interceptor",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[ip[-1, 0]],
            y=[ip[-1, 1]],
            z=[ip[-1, 2]],
            mode="markers",
            marker=dict(size=5, color="#d62728"),
            name="Interceptor now",
            showlegend=False,
        )
    )

    # Closest-approach / hit-miss marker
    ci = episode.closest_idx
    if frame_idx >= ci:
        color = "#2ca02c" if episode.hit else "#d62728"
        label = "HIT" if episode.hit else "MISS"
        fig.add_trace(
            go.Scatter3d(
                x=[episode.interceptor[ci, 0]],
                y=[episode.interceptor[ci, 1]],
                z=[episode.interceptor[ci, 2]],
                mode="markers+text",
                marker=dict(size=8, color=color, symbol="x"),
                text=[f"{label} ({episode.miss_m:.1f} m)"],
                textposition="top center",
                name="Closest approach",
            )
        )

    lim = float(
        max(
            np.max(np.abs(episode.target_true)),
            np.max(np.abs(episode.interceptor)),
            episode.launch_range_m * 0.4,
            100.0,
        )
    )
    fig.update_layout(
        title="3D Engagement Dome",
        scene=dict(
            xaxis_title="East (m)",
            yaxis_title="North (m)",
            zaxis_title="Up (m)",
            aspectmode="cube",
            xaxis=dict(range=[-lim, lim]),
            yaxis=dict(range=[-lim, lim]),
            zaxis=dict(range=[0, max(lim * 0.6, 80)]),
            bgcolor="#0b1220",
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        template="plotly_dark",
        height=520,
    )
    return fig


def ppi_and_altitude(
    episode: Episode,
    frame_idx: int,
) -> go.Figure:
    """2D PPI radar (top-down) + altitude vs range profile."""
    fr = episode.frame(frame_idx)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("PPI Radar (top-down)", "Altitude / Range Profile"),
        specs=[[{"type": "polar"}, {"type": "xy"}]],
        column_widths=[0.48, 0.52],
    )

    obs = fr["radar_obs"]
    valid = fr["radar_valid"]
    tt = fr["target_true"]
    ip = fr["interceptor"]

    def _polar(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.linalg.norm(xy[:, :2], axis=1)
        theta = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
        return r, theta

    # Range rings via layout; plot tracks in polar
    r_t, th_t = _polar(tt)
    fig.add_trace(
        go.Scatterpolar(
            r=r_t,
            theta=th_t,
            mode="lines",
            line=dict(color="#1f77b4", width=2),
            name="True target",
        ),
        row=1,
        col=1,
    )
    if valid.any():
        r_o, th_o = _polar(obs[valid])
        fig.add_trace(
            go.Scatterpolar(
                r=r_o,
                theta=th_o,
                mode="markers",
                marker=dict(size=5, color="#f0c14b"),
                name="Radar",
            ),
            row=1,
            col=1,
        )
    r_i, th_i = _polar(ip)
    fig.add_trace(
        go.Scatterpolar(
            r=r_i,
            theta=th_i,
            mode="lines",
            line=dict(color="#d62728", width=2),
            name="Interceptor",
        ),
        row=1,
        col=1,
    )

    # Altitude vs range-to-origin for target + interceptor
    r_tgt = np.linalg.norm(tt[:, :2], axis=1)
    r_int = np.linalg.norm(ip[:, :2], axis=1)
    fig.add_trace(
        go.Scatter(
            x=r_tgt,
            y=tt[:, 2],
            mode="lines",
            line=dict(color="#1f77b4", width=2),
            name="Target alt",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=r_int,
            y=ip[:, 2],
            mode="lines",
            line=dict(color="#d62728", width=2),
            name="Interceptor alt",
        ),
        row=1,
        col=2,
    )
    # Kill radius band at intercept range (current)
    fig.add_hline(
        y=0,
        line_width=0,
        row=1,
        col=2,
    )
    fig.add_vline(
        x=episode.protected_dome_m,
        line=dict(color="#4a7c59", dash="dash"),
        row=1,
        col=2,
    )

    fig.update_layout(
        template="plotly_dark",
        height=420,
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(orientation="h", y=1.12),
        polar=dict(
            bgcolor="#0b1220",
            radialaxis=dict(
                range=[0, max(float(np.max(r_t)) * 1.1 if len(r_t) else 100.0, 100.0)],
                gridcolor="#334155",
            ),
            angularaxis=dict(gridcolor="#334155"),
        ),
    )
    fig.update_xaxes(title_text="Ground range (m)", row=1, col=2, gridcolor="#334155")
    fig.update_yaxes(title_text="Altitude (m)", row=1, col=2, gridcolor="#334155")
    return fig


def empty_figure(msg: str = "No episode loaded") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    fig.update_layout(template="plotly_dark", height=360)
    return fig
