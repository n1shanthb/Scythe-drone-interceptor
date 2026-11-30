"""Physics-bounded evasive maneuver injection and regime labeling."""

from __future__ import annotations

import numpy as np

from src.data.loaders import REGIME_LABELS, FlightTrajectory
from src.utils.coords import finite_diff_velocity


def _recompute_kinematics(flight: FlightTrajectory, dt: float) -> FlightTrajectory:
    out = flight.copy()
    out.velocity = finite_diff_velocity(out.position, dt)
    acc = np.zeros_like(out.velocity)
    acc[1:] = (out.velocity[1:] - out.velocity[:-1]) / dt
    acc[0] = acc[1]
    # Clamp acceleration to thrust-to-weight style bound
    a_max = float(out.meta.get("a_max_mps2", 18.0))
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    scale = np.minimum(1.0, a_max / np.maximum(norms, 1e-9))
    out.acceleration = acc * scale
    # If clamp engaged heavily, lightly smooth position via velocity integration
    return out


def inject_lateral_weave(
    flight: FlightTrajectory,
    *,
    amp_m: float = 12.0,
    period_s: float = 2.5,
    start_frac: float = 0.35,
    end_frac: float = 0.85,
    a_max_mps2: float = 18.0,
    dt: float = 0.1,
) -> FlightTrajectory:
    """Add a horizontal sinusoidal jink in the body-right direction."""
    out = flight.copy()
    out.meta = {**out.meta, "a_max_mps2": a_max_mps2, "maneuver": "weave"}
    n = out.n_frames
    i0 = int(start_frac * n)
    i1 = int(end_frac * n)
    if i1 - i0 < 5:
        return out

    # Lateral unit vector from mean horizontal velocity
    v_mean = np.mean(out.velocity[i0:i1, :2], axis=0)
    speed = np.linalg.norm(v_mean)
    if speed < 0.5:
        lat = np.array([0.0, 1.0])
    else:
        fwd = v_mean / speed
        lat = np.array([-fwd[1], fwd[0]])  # right-handed horizontal

    t_seg = out.t[i0:i1] - out.t[i0]
    weave = amp_m * np.sin(2.0 * np.pi * t_seg / max(period_s, 1e-3))
    out.position[i0:i1, 0] += weave * lat[0]
    out.position[i0:i1, 1] += weave * lat[1]
    out.regime[i0:i1] = REGIME_LABELS["evasive_jink"]
    return _recompute_kinematics(out, dt)


def inject_pop_up_dive(
    flight: FlightTrajectory,
    *,
    pop_up_m: float = 15.0,
    dive_rate_mps: float = 8.0,
    start_frac: float = 0.5,
    a_max_mps2: float = 18.0,
    dt: float = 0.1,
) -> FlightTrajectory:
    """Altitude pop-up followed by a terminal dive splice."""
    out = flight.copy()
    out.meta = {**out.meta, "a_max_mps2": a_max_mps2, "maneuver": "pop_up_dive"}
    n = out.n_frames
    i0 = int(start_frac * n)
    if n - i0 < 10:
        return out

    mid = i0 + (n - i0) // 3
    # Pop-up
    ramp = np.linspace(0.0, pop_up_m, mid - i0, endpoint=False)
    out.position[i0:mid, 2] += ramp
    out.regime[i0:mid] = REGIME_LABELS["evasive_jink"]

    # Dive toward lower altitude
    t_dive = out.t[mid:] - out.t[mid]
    z0 = out.position[mid, 2]
    z_new = np.maximum(z0 - dive_rate_mps * t_dive, 5.0)
    out.position[mid:, 2] = z_new
    out.regime[mid:] = REGIME_LABELS["terminal_dive"]
    return _recompute_kinematics(out, dt)


def inject_spiral_descent(
    flight: FlightTrajectory,
    *,
    radius_m: float = 20.0,
    descent_mps: float = 3.0,
    period_s: float = 6.0,
    start_frac: float = 0.4,
    a_max_mps2: float = 18.0,
    dt: float = 0.1,
) -> FlightTrajectory:
    """Coordinated spiral descent overlay."""
    out = flight.copy()
    out.meta = {**out.meta, "a_max_mps2": a_max_mps2, "maneuver": "spiral"}
    n = out.n_frames
    i0 = int(start_frac * n)
    if n - i0 < 10:
        return out

    t_seg = out.t[i0:] - out.t[i0]
    ang = 2.0 * np.pi * t_seg / max(period_s, 1e-3)
    out.position[i0:, 0] += radius_m * (np.cos(ang) - 1.0)
    out.position[i0:, 1] += radius_m * np.sin(ang)
    out.position[i0:, 2] = np.maximum(out.position[i0:, 2] - descent_mps * t_seg, 5.0)
    out.regime[i0:] = REGIME_LABELS["evasive_jink"]
    return _recompute_kinematics(out, dt)


def maybe_augment_maneuver(
    flight: FlightTrajectory,
    *,
    cfg: dict | None = None,
    rng: np.random.Generator | None = None,
    dt: float = 0.1,
    p_augment: float = 0.45,
) -> FlightTrajectory:
    """Randomly apply one physics-bounded maneuver with probability p_augment."""
    rng = rng or np.random.default_rng()
    cfg = cfg or {}
    if rng.random() > p_augment:
        return flight

    choice = rng.choice(["weave", "pop_up_dive", "spiral"])
    a_max = float(cfg.get("a_max_mps2", 18.0))
    if choice == "weave":
        return inject_lateral_weave(
            flight,
            amp_m=float(cfg.get("weave_amp_m", 12.0)),
            period_s=float(cfg.get("weave_period_s", 2.5)),
            a_max_mps2=a_max,
            dt=dt,
        )
    if choice == "pop_up_dive":
        return inject_pop_up_dive(
            flight,
            pop_up_m=float(cfg.get("pop_up_m", 15.0)),
            dive_rate_mps=float(cfg.get("dive_rate_mps", 8.0)),
            a_max_mps2=a_max,
            dt=dt,
        )
    return inject_spiral_descent(flight, a_max_mps2=a_max, dt=dt)
