"""Parsers for CMU DJI M100, UZH-FPV ground truth, and TrajAir trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from src.utils.coords import finite_diff_velocity, geodetic_to_enu


REGIME_LABELS = {
    "cruise_approach": 0,
    "hover_loiter": 1,
    "evasive_jink": 2,
    "fixedwing_glide": 3,
    "terminal_dive": 4,
}


@dataclass
class FlightTrajectory:
    """Canonical per-flight telemetry in ENU meters @ uniform sample rate."""

    source_flight_id: str
    source: str  # m100 | uzh_fpv | trajair | synthetic
    t: np.ndarray  # (T,) seconds from start
    position: np.ndarray  # (T, 3) east, north, up
    velocity: np.ndarray  # (T, 3)
    acceleration: np.ndarray  # (T, 3)
    regime: np.ndarray  # (T,) int class ids
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, dtype=np.float64)
        self.position = np.asarray(self.position, dtype=np.float64)
        self.velocity = np.asarray(self.velocity, dtype=np.float64)
        self.acceleration = np.asarray(self.acceleration, dtype=np.float64)
        self.regime = np.asarray(self.regime, dtype=np.int64)
        n = len(self.t)
        for name, arr in (
            ("position", self.position),
            ("velocity", self.velocity),
            ("acceleration", self.acceleration),
            ("regime", self.regime),
        ):
            if len(arr) != n:
                raise ValueError(f"{name} length {len(arr)} != t length {n}")

    @property
    def n_frames(self) -> int:
        return len(self.t)

    def copy(self) -> FlightTrajectory:
        return FlightTrajectory(
            source_flight_id=self.source_flight_id,
            source=self.source,
            t=self.t.copy(),
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            acceleration=self.acceleration.copy(),
            regime=self.regime.copy(),
            meta=dict(self.meta),
        )


def _accel_from_vel(vel: np.ndarray, dt: float) -> np.ndarray:
    acc = np.zeros_like(vel)
    if len(vel) > 1:
        acc[1:] = (vel[1:] - vel[:-1]) / dt
        acc[0] = acc[1]
    return acc


def load_m100_csv(
    path: str | Path,
    *,
    origin_lat: float,
    origin_lon: float,
    origin_alt: float = 0.0,
    min_frames: int = 30,
) -> list[FlightTrajectory]:
    """Load CMU AirLab DJI Matrice 100 consolidated flights.csv."""
    path = Path(path)
    df = pd.read_csv(path)
    # Column names vary slightly across releases; normalize.
    colmap = {c.lower().strip(): c for c in df.columns}

    def col(*names: str) -> str:
        for n in names:
            if n.lower() in colmap:
                return colmap[n.lower()]
        raise KeyError(f"None of {names} found in {list(df.columns)}")

    flight_col = col("flight")
    lat_col = col("latitude", "lat", "gps_lat")
    lon_col = col("longitude", "lon", "gps_lon", "long")
    alt_col = col("altitude", "alt", "gps_alt", "height")
    time_col = col("time", "timestamp", "time_boot_ms", "t")

    # Optional direct velocity columns
    has_vel = all(
        k in colmap
        for k in ("velocity_north", "velocity_east", "velocity_down")
    ) or all(k in colmap for k in ("vn", "ve", "vd"))

    flights: list[FlightTrajectory] = []
    for flight_id, g in df.groupby(flight_col, sort=True):
        g = g.sort_values(time_col)
        if len(g) < min_frames:
            continue
        lat = g[lat_col].to_numpy(dtype=np.float64)
        lon = g[lon_col].to_numpy(dtype=np.float64)
        alt = g[alt_col].to_numpy(dtype=np.float64)
        e, n, u = geodetic_to_enu(lat, lon, alt, origin_lat, origin_lon, origin_alt)
        pos = np.column_stack([e, n, u])

        t_raw = g[time_col].to_numpy(dtype=np.float64)
        # Heuristic: ms timestamps vs seconds
        if np.nanmedian(np.diff(t_raw)) > 5.0:
            t = (t_raw - t_raw[0]) / 1000.0
        else:
            t = t_raw - t_raw[0]

        if has_vel:
            try:
                vn = g[col("velocity_north", "vn")].to_numpy(dtype=np.float64)
                ve = g[col("velocity_east", "ve")].to_numpy(dtype=np.float64)
                vd = g[col("velocity_down", "vd")].to_numpy(dtype=np.float64)
                vel = np.column_stack([ve, vn, -vd])  # ENU: up = -down
            except KeyError:
                dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.2
                vel = finite_diff_velocity(pos, max(dt, 1e-3))
        else:
            dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.2
            vel = finite_diff_velocity(pos, max(dt, 1e-3))

        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.2
        acc = _accel_from_vel(vel, max(dt, 1e-3))
        speed = np.linalg.norm(vel, axis=1)
        regime = np.where(
            speed < 1.5,
            REGIME_LABELS["hover_loiter"],
            REGIME_LABELS["cruise_approach"],
        ).astype(np.int64)

        flights.append(
            FlightTrajectory(
                source_flight_id=f"m100_{flight_id}",
                source="m100",
                t=t,
                position=pos,
                velocity=vel,
                acceleration=acc,
                regime=regime,
                meta={"raw_flight_id": str(flight_id)},
            )
        )
    return flights


def load_uzh_fpv_gt(
    path: str | Path,
    *,
    flight_id: str | None = None,
    min_frames: int = 30,
) -> FlightTrajectory:
    """Load a UZH-FPV groundtruth.txt (timestamp tx ty tz qx qy qz qw)."""
    path = Path(path)
    data = np.loadtxt(path, comments="#")
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < 4:
        raise ValueError(f"Expected at least t,x,y,z columns in {path}")

    t = data[:, 0] - data[0, 0]
    # UZH uses metric local frame; treat as ENU-like (x,y,z)
    pos = data[:, 1:4].astype(np.float64)
    if len(pos) < min_frames:
        raise ValueError(f"Too few frames in {path}: {len(pos)}")

    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    vel = finite_diff_velocity(pos, max(dt, 1e-4))
    acc = _accel_from_vel(vel, max(dt, 1e-4))
    # Racing sequences default to evasive_jink
    regime = np.full(len(t), REGIME_LABELS["evasive_jink"], dtype=np.int64)
    fid = flight_id or f"uzh_{path.stem}"
    return FlightTrajectory(
        source_flight_id=fid,
        source="uzh_fpv",
        t=t.astype(np.float64),
        position=pos,
        velocity=vel,
        acceleration=acc,
        regime=regime,
        meta={"path": str(path)},
    )


def iter_uzh_fpv_dir(root: str | Path, **kwargs) -> Iterator[FlightTrajectory]:
    """Yield all groundtruth*.txt / *.csv under a UZH-FPV extract directory."""
    root = Path(root)
    patterns = ("**/groundtruth*.txt", "**/leica*.txt", "**/*_gt.txt")
    seen: set[Path] = set()
    for pattern in patterns:
        for p in root.glob(pattern):
            if p in seen:
                continue
            seen.add(p)
            try:
                yield load_uzh_fpv_gt(p, **kwargs)
            except (ValueError, OSError):
                continue


def load_trajair_txt(
    path: str | Path,
    *,
    flight_id: str | None = None,
    speed_scale: float = 0.35,
    min_frames: int = 30,
) -> list[FlightTrajectory]:
    """Load a TrajAir processed day file (airport-centered meters).

    TrajAir processed files typically contain columns:
    frame_id, aircraft_id, x, y, z, ...
    We scale velocities via position differencing after optional geometric
    downscaling of GA speeds into Group-1/2 UAV ranges.
    """
    path = Path(path)
    # Flexible whitespace / comma reader
    try:
        df = pd.read_csv(path, sep=None, engine="python", header=None)
    except Exception:
        df = pd.read_csv(path, delim_whitespace=True, header=None)

    if df.shape[1] < 5:
        # Try with header
        df = pd.read_csv(path, sep=None, engine="python")
        cols = {c.lower(): c for c in df.columns}
        id_col = cols.get("aircraft_id", cols.get("id", df.columns[1]))
        x_col = cols.get("x", df.columns[2])
        y_col = cols.get("y", df.columns[3])
        z_col = cols.get("z", df.columns[4])
        t_col = cols.get("frame", cols.get("time", df.columns[0]))
    else:
        # frame, id, x, y, z, ...
        t_col, id_col, x_col, y_col, z_col = 0, 1, 2, 3, 4

    flights: list[FlightTrajectory] = []
    for acid, g in df.groupby(id_col, sort=True):
        g = g.sort_values(t_col)
        if len(g) < min_frames:
            continue
        t_raw = g[t_col].to_numpy(dtype=np.float64)
        t = t_raw - t_raw[0]
        # If frame indices at ~1 Hz, keep as seconds
        if np.nanmedian(np.diff(t_raw)) > 5:
            t = (t_raw - t_raw[0])  # already frame deltas ~1s
        pos = np.column_stack(
            [
                g[x_col].to_numpy(dtype=np.float64) * speed_scale,
                g[y_col].to_numpy(dtype=np.float64) * speed_scale,
                g[z_col].to_numpy(dtype=np.float64) * speed_scale,
            ]
        )
        # Time scale to preserve realistic UAV speeds after spatial scale
        t = t * speed_scale
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
        vel = finite_diff_velocity(pos, max(dt, 1e-3))
        acc = _accel_from_vel(vel, max(dt, 1e-3))
        # Fixed-wing glide default; steep descent -> terminal_dive
        vz = vel[:, 2]
        regime = np.where(
            vz < -3.0,
            REGIME_LABELS["terminal_dive"],
            REGIME_LABELS["fixedwing_glide"],
        ).astype(np.int64)
        base = flight_id or path.stem
        flights.append(
            FlightTrajectory(
                source_flight_id=f"trajair_{base}_{acid}",
                source="trajair",
                t=t.astype(np.float64),
                position=pos,
                velocity=vel,
                acceleration=acc,
                regime=regime,
                meta={"aircraft_id": str(acid), "speed_scale": speed_scale},
            )
        )
    return flights


def make_synthetic_flight(
    flight_id: str,
    *,
    kind: str = "cruise",
    duration_s: float = 20.0,
    dt: float = 0.1,
    seed: int = 0,
) -> FlightTrajectory:
    """Generate a simple physics-ish synthetic trajectory for unit tests."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration_s + 1e-9, dt)
    n = len(t)
    pos = np.zeros((n, 3), dtype=np.float64)

    if kind == "hover":
        pos[:, 0] = 200.0 + rng.normal(0, 0.2, n)
        pos[:, 1] = 50.0 + rng.normal(0, 0.2, n)
        pos[:, 2] = 40.0 + rng.normal(0, 0.1, n)
        regime_id = REGIME_LABELS["hover_loiter"]
    elif kind == "evasive":
        pos[:, 0] = 400.0 - 15.0 * t + 8.0 * np.sin(2.0 * np.pi * t / 2.5)
        pos[:, 1] = 100.0 + 10.0 * np.sin(2.0 * np.pi * t / 3.0)
        pos[:, 2] = 60.0 + 5.0 * np.sin(2.0 * np.pi * t / 4.0)
        regime_id = REGIME_LABELS["evasive_jink"]
    elif kind == "dive":
        pos[:, 0] = 500.0 - 20.0 * t
        pos[:, 1] = 0.0
        pos[:, 2] = np.maximum(80.0 - 6.0 * t, 5.0)
        regime_id = REGIME_LABELS["terminal_dive"]
    elif kind == "fixedwing":
        pos[:, 0] = 600.0 - 25.0 * t
        pos[:, 1] = 30.0 * np.sin(0.05 * t)
        pos[:, 2] = 100.0 - 1.0 * t
        regime_id = REGIME_LABELS["fixedwing_glide"]
    else:  # cruise
        pos[:, 0] = 450.0 - 12.0 * t
        pos[:, 1] = 20.0 + 0.5 * t
        pos[:, 2] = 50.0 + 0.2 * np.sin(0.3 * t)
        regime_id = REGIME_LABELS["cruise_approach"]

    vel = finite_diff_velocity(pos, dt)
    acc = _accel_from_vel(vel, dt)
    return FlightTrajectory(
        source_flight_id=flight_id,
        source="synthetic",
        t=t,
        position=pos,
        velocity=vel,
        acceleration=acc,
        regime=np.full(n, regime_id, dtype=np.int64),
        meta={"kind": kind},
    )
