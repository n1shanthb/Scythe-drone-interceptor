"""Plotly 3D engagement dome (go.Frame animation), 2D PPI, altitude profile."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.guidance.interceptor_sim import Episode

FPS = 15.0
FRAME_MS = int(round(1000.0 / FPS))


def _sphere_mesh(radius: float, n: int = 18) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


def _quadcopter_x(
    center: np.ndarray,
    vel: np.ndarray | None = None,
    arm_m: float = 7.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """X-shaped 3D quadcopter arms (two diagonals) in the horizontal plane."""
    c = np.asarray(center, dtype=np.float64).reshape(3)
    yaw = 0.0
    if vel is not None:
        v = np.asarray(vel, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(v[:2])) > 1e-3:
            yaw = float(np.arctan2(v[0], v[1]))
    cy, sy = np.cos(yaw), np.sin(yaw)
    # Body-frame arms along (±1, ±1) then rotate yaw about Up
    d1 = np.array([sy + cy, cy - sy, 0.0]) * (arm_m / np.sqrt(2.0))
    d2 = np.array([sy - cy, cy + sy, 0.0]) * (arm_m / np.sqrt(2.0))
    # Polyline: arm1a — center — arm1b — NaN — arm2a — center — arm2b
    xs = np.array([c[0] - d1[0], c[0], c[0] + d1[0], np.nan, c[0] - d2[0], c[0], c[0] + d2[0]])
    ys = np.array([c[1] - d1[1], c[1], c[1] + d1[1], np.nan, c[1] - d2[1], c[1], c[1] + d2[1]])
    zs = np.array([c[2], c[2], c[2], np.nan, c[2], c[2], c[2]])
    return xs, ys, zs


def _frame_indices(n: int, dt: float, fps: float = FPS) -> np.ndarray:
    """Subsample sim ticks so Plotly plays near ``fps`` wall-clock."""
    if n <= 1:
        return np.array([0], dtype=int)
    sim_hz = 1.0 / max(dt, 1e-6)
    stride = max(1, int(round(sim_hz / fps)))
    idx = np.arange(0, n, stride, dtype=int)
    if idx[-1] != n - 1:
        idx = np.concatenate([idx, [n - 1]])
    return idx


def _scene_limits(episode: Episode) -> float:
    return float(
        max(
            np.max(np.abs(episode.target_true)),
            np.max(np.abs(episode.interceptor)),
            episode.launch_range_m * 0.4,
            100.0,
        )
    )


def _dynamic_traces_for_frame(
    episode: Episode,
    i: int,
    *,
    show_uncertainty: bool,
) -> list[go.BaseTraceType]:
    """Mutable traces updated by each go.Frame (trails + craft + prediction)."""
    tt = episode.target_true[: i + 1]
    obs = episode.radar_obs[: i + 1]
    valid = episode.radar_valid[: i + 1]
    ip = episode.interceptor[: i + 1]
    iv = episode.interceptor_vel[i]
    tv = episode.target_vel[i]
    pred = episode.predicted[i]
    pred_std = None if episode.predicted_std is None else episode.predicted_std[i]

    traces: list[Any] = []

    traces.append(
        go.Scatter3d(
            x=tt[:, 0],
            y=tt[:, 1],
            z=tt[:, 2],
            mode="lines",
            line=dict(color="#1f77b4", width=4),
            name="True target",
            legendgroup="tgt",
        )
    )
    if valid.any():
        traces.append(
            go.Scatter3d(
                x=obs[valid, 0],
                y=obs[valid, 1],
                z=obs[valid, 2],
                mode="markers",
                marker=dict(size=3, color="#f0c14b", opacity=0.85),
                name="Radar detections",
                legendgroup="radar",
            )
        )
    else:
        traces.append(
            go.Scatter3d(
                x=[None],
                y=[None],
                z=[None],
                mode="markers",
                marker=dict(size=3, color="#f0c14b"),
                name="Radar detections",
                legendgroup="radar",
                showlegend=True,
            )
        )
    if (~valid).any():
        traces.append(
            go.Scatter3d(
                x=obs[~valid, 0],
                y=obs[~valid, 1],
                z=obs[~valid, 2],
                mode="markers",
                marker=dict(size=2, color="#888888", opacity=0.35, symbol="x"),
                name="Dropout holds",
                legendgroup="drop",
            )
        )
    else:
        traces.append(
            go.Scatter3d(
                x=[None],
                y=[None],
                z=[None],
                mode="markers",
                marker=dict(size=2, color="#888888", symbol="x"),
                name="Dropout holds",
                legendgroup="drop",
                showlegend=True,
            )
        )

    traces.append(
        go.Scatter3d(
            x=pred[:, 0],
            y=pred[:, 1],
            z=pred[:, 2],
            mode="lines+markers",
            line=dict(color="#9467bd", width=3, dash="dot"),
            marker=dict(size=2, color="#9467bd"),
            name="Predicted path",
            legendgroup="pred",
        )
    )

    # Honest uncertainty only — model σ when available; never decorative ±Y offsets
    if show_uncertainty and pred_std is not None and np.any(np.isfinite(pred_std)):
        sig = np.linalg.norm(np.nan_to_num(pred_std, nan=0.0), axis=1)
        # Lateral offset along a horizontal perpendicular to the mean prediction step
        if len(pred) >= 2:
            step = pred[-1] - pred[0]
        else:
            step = np.array([1.0, 0.0, 0.0])
        lat = np.array([-step[1], step[0], 0.0], dtype=np.float64)
        ln = float(np.linalg.norm(lat))
        lat = lat / ln if ln > 1e-9 else np.array([0.0, 1.0, 0.0])
        up = pred + lat.reshape(1, 3) * sig.reshape(-1, 1)
        dn = pred - lat.reshape(1, 3) * sig.reshape(-1, 1)
        traces.append(
            go.Scatter3d(
                x=up[:, 0],
                y=up[:, 1],
                z=up[:, 2],
                mode="lines",
                line=dict(color="rgba(148,103,189,0.45)", width=2),
                name="Pred ±1σ",
                legendgroup="uncert",
            )
        )
        traces.append(
            go.Scatter3d(
                x=dn[:, 0],
                y=dn[:, 1],
                z=dn[:, 2],
                mode="lines",
                line=dict(color="rgba(148,103,189,0.45)", width=2),
                name="Pred −1σ",
                legendgroup="uncert",
                showlegend=False,
            )
        )
    else:
        # Placeholder invisible traces keep frame trace count stable
        traces.append(
            go.Scatter3d(
                x=[None],
                y=[None],
                z=[None],
                mode="lines",
                name="Pred ±1σ",
                legendgroup="uncert",
                showlegend=False,
            )
        )
        traces.append(
            go.Scatter3d(
                x=[None],
                y=[None],
                z=[None],
                mode="lines",
                name="Pred −1σ",
                legendgroup="uncert",
                showlegend=False,
            )
        )

    traces.append(
        go.Scatter3d(
            x=ip[:, 0],
            y=ip[:, 1],
            z=ip[:, 2],
            mode="lines",
            line=dict(color="#d62728", width=5),
            name="Interceptor",
            legendgroup="int",
        )
    )

    # X-shaped quadcopter at current target
    qx, qy, qz = _quadcopter_x(tt[-1], tv, arm_m=8.0)
    traces.append(
        go.Scatter3d(
            x=qx,
            y=qy,
            z=qz,
            mode="lines",
            line=dict(color="#4cc9f0", width=8),
            name="Target craft",
            legendgroup="craft",
        )
    )

    # Directional cone along interceptor velocity
    speed = float(np.linalg.norm(iv)) + 1e-9
    u, v, w = (iv / speed) * max(12.0, min(28.0, speed * 0.35))
    traces.append(
        go.Cone(
            x=[float(ip[-1, 0])],
            y=[float(ip[-1, 1])],
            z=[float(ip[-1, 2])],
            u=[float(u)],
            v=[float(v)],
            w=[float(w)],
            anchor="tail",
            sizemode="absolute",
            sizeref=10.0,
            colorscale=[[0, "#d62728"], [1, "#ff6b6b"]],
            showscale=False,
            name="Interceptor craft",
            legendgroup="cone",
            showlegend=True,
        )
    )

    # Capture sphere on / after closest approach
    ci = episode.closest_idx
    if i >= ci:
        color = "#2ca02c" if episode.hit else "#d62728"
        label = "HIT" if episode.hit else "MISS"
        cx, cy, cz = episode.interceptor[ci]
        xs, ys, zs = _sphere_mesh(episode.kill_radius_m, n=12)
        traces.append(
            go.Surface(
                x=xs + cx,
                y=ys + cy,
                z=zs + cz,
                opacity=0.28,
                colorscale=[[0, color], [1, color]],
                showscale=False,
                name=f"{label} ({episode.miss_m:.1f} m)",
                hoverinfo="name",
                legendgroup="cap",
                showlegend=True,
            )
        )
    else:
        traces.append(
            go.Surface(
                x=[[0, 0], [0, 0]],
                y=[[0, 0], [0, 0]],
                z=[[0, 0], [0, 0]],
                opacity=0.0,
                showscale=False,
                name="Capture",
                legendgroup="cap",
                showlegend=False,
                hoverinfo="skip",
            )
        )

    return traces


def engagement_dome_3d(
    episode: Episode,
    frame_idx: int = 0,
    *,
    show_uncertainty: bool = True,
    animate: bool = True,
) -> go.Figure:
    """3D engagement dome with native Plotly Play/Pause frames (~15 FPS)."""
    fig = go.Figure()
    lim = _scene_limits(episode)

    # --- Static backdrop (not animated) ---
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
            legendgroup="dome",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[0.0],
            y=[0.0],
            z=[0.0],
            mode="markers",
            marker=dict(size=6, color="#c45c26", symbol="diamond"),
            name="Defended asset",
            legendgroup="asset",
        )
    )

    n_static = len(fig.data)
    dt = float(episode.t[1] - episode.t[0]) if episode.n_frames > 1 else 0.05
    indices = _frame_indices(episode.n_frames, dt) if animate else np.array(
        [int(np.clip(frame_idx, 0, max(episode.n_frames - 1, 0)))], dtype=int
    )
    i0 = int(indices[0])

    # Honest uncertainty gate: ignore decorative request when model has no σ
    use_uncert = bool(show_uncertainty and episode.has_uncertainty)

    for tr in _dynamic_traces_for_frame(episode, i0, show_uncertainty=use_uncert):
        fig.add_trace(tr)

    if animate and len(indices) > 1:
        frames = []
        for i in indices:
            dyn = _dynamic_traces_for_frame(episode, int(i), show_uncertainty=use_uncert)
            frames.append(
                go.Frame(
                    data=dyn,
                    traces=list(range(n_static, n_static + len(dyn))),
                    name=str(int(i)),
                )
            )
        fig.frames = frames

        sliders = [
            {
                "active": 0,
                "yanchor": "top",
                "xanchor": "left",
                "currentvalue": {
                    "prefix": "Frame: ",
                    "visible": True,
                    "xanchor": "right",
                },
                "transition": {"duration": 0},
                "pad": {"b": 10, "t": 40},
                "len": 0.9,
                "x": 0.05,
                "y": 0.0,
                "steps": [
                    {
                        "args": [
                            [str(int(i))],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                        "label": f"{episode.t[int(i)]:.1f}s",
                        "method": "animate",
                    }
                    for i in indices
                ],
            }
        ]
        updatemenus = [
            {
                "type": "buttons",
                "direction": "left",
                "showactive": False,
                "x": 0.05,
                "y": 0.08,
                "xanchor": "left",
                "yanchor": "top",
                "pad": {"r": 10, "t": 0},
                "buttons": [
                    {
                        "label": "▶ Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": FRAME_MS, "redraw": True},
                                "fromcurrent": True,
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "⏸ Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ]
    else:
        sliders = []
        updatemenus = []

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
        margin=dict(l=0, r=0, t=48, b=80),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.08,
            xanchor="left",
            x=0.0,
        ),
        template="plotly_dark",
        height=620,
        updatemenus=updatemenus,
        sliders=sliders,
        uirevision="engagement-dome",
    )
    return fig


def ppi_and_altitude(
    episode: Episode,
    frame_idx: int,
) -> go.Figure:
    """2D PPI radar (top-down) + altitude vs range — shown below the 3D dome."""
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
    fig.add_vline(
        x=episode.protected_dome_m,
        line=dict(color="#4a7c59", dash="dash"),
        row=1,
        col=2,
    )

    fig.update_layout(
        template="plotly_dark",
        height=420,
        margin=dict(l=40, r=20, t=50, b=60),
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0.0),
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
