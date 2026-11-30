"""Parsers for CMU DJI M100, UZH-FPV ground truth, and TrajAir trajectories."""

from __future__ import annotations

import re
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
    """Load CMU AirLab DJI Matrice 100 consolidated flights.csv.

    Official CSV uses:
    ``position_x`` = longitude (deg), ``position_y`` = latitude (deg),
    ``position_z`` = altitude MSL (m), plus ``velocity_{x,y,z}``.
    The ``altitude`` column is commanded cruise altitude, not GPS height.
    """
    path = Path(path)
    df = pd.read_csv(path, low_memory=False)
    colmap = {c.lower().strip(): c for c in df.columns}

    def col(*names: str) -> str:
        for n in names:
            if n.lower() in colmap:
                return colmap[n.lower()]
        raise KeyError(f"None of {names} found in {list(df.columns)}")

    flight_col = col("flight")
    time_col = col("time", "timestamp", "time_boot_ms", "t")

    # Prefer explicit lat/lon; fall back to AirLab position_x/y/z convention.
    has_latlon = "latitude" in colmap or "lat" in colmap
    if has_latlon:
        lat_col = col("latitude", "lat", "gps_lat")
        lon_col = col("longitude", "lon", "gps_lon", "long")
        alt_col = col("gps_alt", "position_z", "alt", "height")
    else:
        # position_x=lon, position_y=lat, position_z=MSL alt
        lon_col = col("position_x", "longitude", "lon")
        lat_col = col("position_y", "latitude", "lat")
        alt_col = col("position_z", "gps_alt")

    has_ned_vel = all(k in colmap for k in ("velocity_north", "velocity_east", "velocity_down"))
    has_xyz_vel = all(k in colmap for k in ("velocity_x", "velocity_y", "velocity_z"))

    flights: list[FlightTrajectory] = []
    for flight_id, g in df.groupby(flight_col, sort=True):
        g = g.sort_values(time_col).copy()
        lat = g[lat_col].to_numpy(dtype=np.float64)
        lon = g[lon_col].to_numpy(dtype=np.float64)
        alt = g[alt_col].to_numpy(dtype=np.float64)
        # Drop invalid GPS rows (zeros / NaN)
        valid = (
            np.isfinite(lat)
            & np.isfinite(lon)
            & np.isfinite(alt)
            & (np.abs(lat) > 1e-3)
            & (np.abs(lon) > 1e-3)
        )
        g = g.loc[valid]
        lat, lon, alt = lat[valid], lon[valid], alt[valid]
        if len(g) < min_frames:
            continue

        e, n, u = geodetic_to_enu(lat, lon, alt, origin_lat, origin_lon, origin_alt)
        pos = np.column_stack([e, n, u])

        t_raw = g[time_col].to_numpy(dtype=np.float64)
        if np.nanmedian(np.diff(t_raw)) > 5.0:
            t = (t_raw - t_raw[0]) / 1000.0
        else:
            t = t_raw - t_raw[0]

        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.2
        dt = max(dt, 1e-3)
        if has_ned_vel:
            vn = g[col("velocity_north")].to_numpy(dtype=np.float64)
            ve = g[col("velocity_east")].to_numpy(dtype=np.float64)
            vd = g[col("velocity_down")].to_numpy(dtype=np.float64)
            vel = np.column_stack([ve, vn, -vd])
        elif has_xyz_vel:
            # AirLab export: treat velocity_x/y/z as local ENU-like components.
            vx = g[col("velocity_x")].to_numpy(dtype=np.float64)
            vy = g[col("velocity_y")].to_numpy(dtype=np.float64)
            vz = g[col("velocity_z")].to_numpy(dtype=np.float64)
            vel = np.column_stack([vx, vy, vz])
        else:
            vel = finite_diff_velocity(pos, dt)

        acc = _accel_from_vel(vel, dt)
        if "linear_acceleration_x" in colmap:
            # Prefer measured specific force / accel when present (still ENU-ish)
            ax = g[col("linear_acceleration_x")].to_numpy(dtype=np.float64)
            ay = g[col("linear_acceleration_y")].to_numpy(dtype=np.float64)
            az = g[col("linear_acceleration_z")].to_numpy(dtype=np.float64)
            # Remove gravity bias approx on z if magnitude ~9.8
            if np.nanmedian(np.abs(az)) > 5.0:
                az = az + 9.81
            acc = np.column_stack([ax, ay, az])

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


_LEICA_MEAS = re.compile(
    r"^3,(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+),.*?"
    r"%R1P,0,\d+:(\d+),([-\d.]+),([-\d.]+),([-\d.]+),",
    re.MULTILINE,
)


def parse_uzh_leica_text(text: str) -> np.ndarray:
    """Parse raw Leica MS60 log text into (N, 4) array: t_unix, x, y, z meters."""
    from datetime import datetime

    rows: list[tuple[float, float, float, float]] = []
    for m in _LEICA_MEAS.finditer(text):
        if m.group(2) not in {"0", "1284"}:
            continue
        ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").timestamp()
        x, y, z = float(m.group(3)), float(m.group(4)), float(m.group(5))
        if x == 0.0 and y == 0.0 and z == 0.0:
            continue
        rows.append((ts, x, y, z))
    if not rows:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def load_uzh_fpv_gt(
    path: str | Path,
    *,
    flight_id: str | None = None,
    min_frames: int = 30,
) -> FlightTrajectory:
    """Load UZH-FPV ground truth from aligned GT text or raw Leica MS60 log."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="ignore")

    if "%R1P" in raw or "leica" in path.name.lower():
        arr = parse_uzh_leica_text(raw)
        if len(arr) < min_frames:
            raise ValueError(f"Too few Leica samples in {path}: {len(arr)}")
        t = arr[:, 0] - arr[0, 0]
        pos = arr[:, 1:4]
    else:
        data = np.loadtxt(path, comments="#")
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.shape[1] < 4:
            raise ValueError(f"Expected at least t,x,y,z columns in {path}")
        t = data[:, 0] - data[0, 0]
        pos = data[:, 1:4].astype(np.float64)
        if len(pos) < min_frames:
            raise ValueError(f"Too few frames in {path}: {len(pos)}")

    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    vel = finite_diff_velocity(pos, max(dt, 1e-4))
    acc = _accel_from_vel(vel, max(dt, 1e-4))
    regime = np.full(len(t), REGIME_LABELS["evasive_jink"], dtype=np.int64)
    fid = flight_id or f"uzh_{path.parent.name if path.stem == 'leica' else path.stem}"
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
    """Yield trajectories from groundtruth*.txt or raw leica.txt extracts."""
    root = Path(root)
    patterns = ("**/groundtruth*.txt", "**/leica.txt", "**/leica*.txt", "**/*_gt.txt")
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
    """Load a TrajAir processed scene file.

    Processed TrajAir columns are:
    ``frame, aircraft_id, x_km, y_km, z_km, wind_x, wind_y`` at 1 Hz.
    Positions are converted to meters then optionally downscaled into a
    Group-1/2 UAV kinematic envelope via ``speed_scale``.
    """
    path = Path(path)
    try:
        df = pd.read_csv(path, sep=None, engine="python", header=None)
    except Exception:
        df = pd.read_csv(path, sep=r"\s+", engine="python", header=None)

    if df.shape[1] < 5:
        df = pd.read_csv(path, sep=None, engine="python")
        cols = {c.lower(): c for c in df.columns}
        id_col = cols.get("aircraft_id", cols.get("id", df.columns[1]))
        x_col = cols.get("x", df.columns[2])
        y_col = cols.get("y", df.columns[3])
        z_col = cols.get("z", df.columns[4])
        t_col = cols.get("frame", cols.get("time", df.columns[0]))
    else:
        t_col, id_col, x_col, y_col, z_col = 0, 1, 2, 3, 4

    flights: list[FlightTrajectory] = []
    for acid, g in df.groupby(id_col, sort=True):
        g = g.sort_values(t_col)
        if len(g) < min_frames:
            continue
        t_raw = g[t_col].to_numpy(dtype=np.float64)
        t = t_raw - t_raw[0]
        # TrajAir processed x/y/z are in kilometers
        pos_m = np.column_stack(
            [
                g[x_col].to_numpy(dtype=np.float64) * 1000.0,
                g[y_col].to_numpy(dtype=np.float64) * 1000.0,
                g[z_col].to_numpy(dtype=np.float64) * 1000.0,
            ]
        )
        pos = pos_m * speed_scale
        t = t * speed_scale
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
        vel = finite_diff_velocity(pos, max(dt, 1e-3))
        acc = _accel_from_vel(vel, max(dt, 1e-3))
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
