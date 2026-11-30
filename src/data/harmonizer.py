"""Resample trajectories to a uniform 10 Hz ENU tactical frame."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from src.data.loaders import FlightTrajectory, REGIME_LABELS
from src.utils.coords import finite_diff_velocity, rotate_yaw


def resample_trajectory(
    flight: FlightTrajectory,
    *,
    dt: float = 0.1,
    min_duration_s: float = 3.0,
) -> FlightTrajectory:
    """Cubic-spline resample position to uniform dt; recompute vel/acc causally."""
    if flight.n_frames < 4:
        raise ValueError(f"Need >=4 frames to resample, got {flight.n_frames}")

    t = flight.t
    # Drop non-monotonic / duplicate timestamps
    order = np.argsort(t)
    t = t[order]
    pos = flight.position[order]
    regime = flight.regime[order]
    uniq = np.concatenate([[True], np.diff(t) > 1e-6])
    t = t[uniq]
    pos = pos[uniq]
    regime = regime[uniq]
    if len(t) < 4:
        raise ValueError("Too few unique timestamps after dedupe")

    duration = float(t[-1] - t[0])
    if duration < min_duration_s:
        raise ValueError(f"Flight too short: {duration:.2f}s < {min_duration_s}s")

    t_new = np.arange(0.0, duration + 1e-9, dt)
    # Keep at least history+horizon room
    if len(t_new) < 50:
        raise ValueError(f"Resampled length too short: {len(t_new)}")

    cs = CubicSpline(t - t[0], pos, axis=0)
    pos_new = cs(t_new)
    vel_new = finite_diff_velocity(pos_new, dt)
    acc_new = np.zeros_like(vel_new)
    acc_new[1:] = (vel_new[1:] - vel_new[:-1]) / dt
    acc_new[0] = acc_new[1]

    # Nearest-neighbor regime on original timeline
    idx = np.searchsorted(t - t[0], t_new, side="right") - 1
    idx = np.clip(idx, 0, len(regime) - 1)
    regime_new = regime[idx]

    return FlightTrajectory(
        source_flight_id=flight.source_flight_id,
        source=flight.source,
        t=t_new,
        position=pos_new,
        velocity=vel_new,
        acceleration=acc_new,
        regime=regime_new.astype(np.int64),
        meta={**flight.meta, "resample_dt": dt},
    )


def randomize_entry_geometry(
    flight: FlightTrajectory,
    *,
    yaw_rad: float | None = None,
    rng: np.random.Generator | None = None,
) -> FlightTrajectory:
    """Apply SE(2) yaw rotation so models cannot memorize runway headings."""
    rng = rng or np.random.default_rng()
    yaw = float(rng.uniform(0.0, 2.0 * np.pi) if yaw_rad is None else yaw_rad)
    out = flight.copy()
    e, n = rotate_yaw(out.position[:, 0], out.position[:, 1], yaw)
    out.position[:, 0] = e
    out.position[:, 1] = n
    ve, vn = rotate_yaw(out.velocity[:, 0], out.velocity[:, 1], yaw)
    out.velocity[:, 0] = ve
    out.velocity[:, 1] = vn
    ae, an = rotate_yaw(out.acceleration[:, 0], out.acceleration[:, 1], yaw)
    out.acceleration[:, 0] = ae
    out.acceleration[:, 1] = an
    out.meta = {**out.meta, "entry_yaw_rad": yaw}
    return out


def translate_relative_to_asset(
    flight: FlightTrajectory,
    *,
    asset_xy: tuple[float, float] = (0.0, 0.0),
) -> FlightTrajectory:
    """Shift so defended asset is at (0,0,*) — keeps altitude absolute."""
    out = flight.copy()
    out.position[:, 0] -= asset_xy[0]
    out.position[:, 1] -= asset_xy[1]
    return out


def place_inbound_toward_origin(
    flight: FlightTrajectory,
    *,
    end_offset_xy: tuple[float, float] = (50.0, 0.0),
) -> FlightTrajectory:
    """Translate so the final XY is near the defended asset.

    Real logs (M100 GPS, TrajAir runway frame, UZH Leica) live in arbitrary
    local/geodetic frames. Recenter them as inbound tracks ending near origin
    so radar range/engagement geometry is meaningful.
    """
    out = flight.copy()
    out.position[:, 0] -= out.position[-1, 0] - end_offset_xy[0]
    out.position[:, 1] -= out.position[-1, 1] - end_offset_xy[1]
    # Keep altitude as-is (already meters); clamp floor slightly above ground
    out.position[:, 2] = np.maximum(out.position[:, 2], 2.0)
    out.meta = {**out.meta, "placed_inbound": True}
    return out


def harmonize_flight(
    flight: FlightTrajectory,
    *,
    dt: float = 0.1,
    randomize_yaw: bool = True,
    place_inbound: bool = True,
    rng: np.random.Generator | None = None,
) -> FlightTrajectory:
    """Full Milestone-1 harmonization: resample, recenter, optional yaw spin."""
    resampled = resample_trajectory(flight, dt=dt)
    if place_inbound:
        resampled = place_inbound_toward_origin(resampled)
    if randomize_yaw:
        resampled = randomize_entry_geometry(resampled, rng=rng)
    return resampled


def majority_regime(regime: np.ndarray) -> int:
    """Return the majority regime id (ties -> lowest id)."""
    vals, counts = np.unique(regime, return_counts=True)
    return int(vals[np.argmax(counts)])


def regime_name(regime_id: int) -> str:
    for name, rid in REGIME_LABELS.items():
        if rid == regime_id:
            return name
    return f"unknown_{regime_id}"
