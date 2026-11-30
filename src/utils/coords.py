"""Geodetic / ENU / spherical / target-body frame transforms."""

from __future__ import annotations

import numpy as np

# WGS-84 semi-major axis and eccentricity squared
_WGS84_A = 6_378_137.0
_WGS84_E2 = 6.69437999014e-3


def _deg2rad(deg: np.ndarray | float) -> np.ndarray | float:
    return np.asarray(deg, dtype=np.float64) * (np.pi / 180.0)


def geodetic_to_enu(
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
    alt_m: np.ndarray | float,
    origin_lat_deg: float,
    origin_lon_deg: float,
    origin_alt_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert WGS-84 lat/lon/alt to local East-North-Up meters.

    Parameters
    ----------
    lat_deg, lon_deg, alt_m :
        Arrays or scalars of geodetic coordinates.
    origin_* :
        Local tangent-plane origin.

    Returns
    -------
    east, north, up : np.ndarray
        ENU coordinates in meters relative to the origin.
    """
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    alt = np.asarray(alt_m, dtype=np.float64)

    lat_r = _deg2rad(lat)
    lon_r = _deg2rad(lon)
    o_lat = float(_deg2rad(origin_lat_deg))
    o_lon = float(_deg2rad(origin_lon_deg))

    def _ecef(la: np.ndarray, lo: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sin_la = np.sin(la)
        cos_la = np.cos(la)
        n = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * sin_la**2)
        x = (n + h) * cos_la * np.cos(lo)
        y = (n + h) * cos_la * np.sin(lo)
        z = (n * (1.0 - _WGS84_E2) + h) * sin_la
        return x, y, z

    x, y, z = _ecef(lat_r, lon_r, alt)
    x0, y0, z0 = _ecef(
        np.asarray(o_lat),
        np.asarray(o_lon),
        np.asarray(origin_alt_m, dtype=np.float64),
    )

    dx = x - x0
    dy = y - y0
    dz = z - z0

    sin_ol = np.sin(o_lat)
    cos_ol = np.cos(o_lat)
    sin_lon = np.sin(o_lon)
    cos_lon = np.cos(o_lon)

    east = -sin_lon * dx + cos_lon * dy
    north = -sin_ol * cos_lon * dx - sin_ol * sin_lon * dy + cos_ol * dz
    up = cos_ol * cos_lon * dx + cos_ol * sin_lon * dy + sin_ol * dz
    return east.astype(np.float64), north.astype(np.float64), up.astype(np.float64)


def enu_to_spherical(
    east: np.ndarray | float,
    north: np.ndarray | float,
    up: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert ENU meters to spherical (range, azimuth, elevation).

    Azimuth is radians from North toward East (clockwise from N),
    elevation is radians above the horizontal plane.
    """
    e = np.asarray(east, dtype=np.float64)
    n = np.asarray(north, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    r = np.sqrt(e**2 + n**2 + u**2)
    # Avoid divide-by-zero at the origin
    r_safe = np.maximum(r, 1e-12)
    az = np.arctan2(e, n)
    el = np.arcsin(np.clip(u / r_safe, -1.0, 1.0))
    return r.astype(np.float64), az.astype(np.float64), el.astype(np.float64)


def spherical_to_enu(
    range_m: np.ndarray | float,
    az_rad: np.ndarray | float,
    el_rad: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert spherical (range, az, el) back to ENU meters."""
    r = np.asarray(range_m, dtype=np.float64)
    az = np.asarray(az_rad, dtype=np.float64)
    el = np.asarray(el_rad, dtype=np.float64)
    cos_el = np.cos(el)
    east = r * cos_el * np.sin(az)
    north = r * cos_el * np.cos(az)
    up = r * np.sin(el)
    return east.astype(np.float64), north.astype(np.float64), up.astype(np.float64)


def rotate_yaw(
    east: np.ndarray,
    north: np.ndarray,
    yaw_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate horizontal ENU by yaw (counter-clockwise about Up)."""
    c = np.cos(yaw_rad)
    s = np.sin(yaw_rad)
    e = np.asarray(east, dtype=np.float64)
    n = np.asarray(north, dtype=np.float64)
    e2 = c * e - s * n
    n2 = s * e + c * n
    return e2, n2


def target_body_frame(
    positions: np.ndarray,
    velocity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Translate to latest position and rotate into horizontal velocity frame.

    Parameters
    ----------
    positions :
        Array of shape (T, 3) in ENU meters.
    velocity :
        Array of shape (3,) — reference velocity at the latest valid tick.

    Returns
    -------
    local_pos : (T, 3)
        Positions relative to the last sample, rotated so +X aligns with
        horizontal velocity (falls back to +X world East if nearly static).
    R : (3, 3)
        Rotation matrix that maps world ENU -> body frame.
    yaw : float
        Yaw used for the horizontal alignment (radians).
    """
    pos = np.asarray(positions, dtype=np.float64)
    vel = np.asarray(velocity, dtype=np.float64).reshape(3)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must be (T, 3), got {pos.shape}")

    origin = pos[-1]
    centered = pos - origin

    v_h = vel[:2]
    speed_h = float(np.linalg.norm(v_h))
    if speed_h < 1e-3:
        yaw = 0.0
    else:
        # Angle of velocity in ENU: atan2(east, north) then convert to
        # rotation that maps velocity onto +X (east-like body axis).
        yaw = float(np.arctan2(v_h[0], v_h[1]))

    c = np.cos(yaw)
    s = np.sin(yaw)
    # Rotate about Up so that world heading maps to +X body:
    # body_x =  sin(yaw)*E + cos(yaw)*N   (along velocity)
    # body_y =  cos(yaw)*E - sin(yaw)*N   (right)
    # body_z =  U
    R = np.array(
        [
            [s, c, 0.0],
            [c, -s, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    local = centered @ R.T
    return local, R, yaw


def finite_diff_velocity(positions: np.ndarray, dt: float) -> np.ndarray:
    """Causal backward finite-difference velocity (shape (T, 3))."""
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must be (T, 3), got {pos.shape}")
    if dt <= 0:
        raise ValueError("dt must be positive")
    vel = np.zeros_like(pos)
    if len(pos) > 1:
        vel[1:] = (pos[1:] - pos[:-1]) / dt
        vel[0] = vel[1]
    return vel
