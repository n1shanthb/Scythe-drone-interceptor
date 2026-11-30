"""Spherical radar measurement model with noise, glint, and Markov dropouts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.loaders import FlightTrajectory
from src.utils.coords import enu_to_spherical, spherical_to_enu


@dataclass
class RadarConfig:
    sigma_r_m: float = 2.5
    sigma_theta_deg: float = 0.5
    sigma_phi_deg: float = 0.5
    sigma_vr_mps: float = 0.5
    glint_prob: float = 0.02
    glint_scale: float = 8.0
    p_drop: float = 0.08
    p_recover: float = 0.35
    min_burst_frames: int = 3
    max_burst_frames: int = 20
    # Gauss-Markov correlation time (seconds) for angle/range noise
    corr_time_s: float = 0.5


def radar_config_from_dict(d: dict) -> RadarConfig:
    drop = d.get("dropout", {})
    return RadarConfig(
        sigma_r_m=float(d.get("sigma_r_m", 2.5)),
        sigma_theta_deg=float(d.get("sigma_theta_deg", 0.5)),
        sigma_phi_deg=float(d.get("sigma_phi_deg", 0.5)),
        sigma_vr_mps=float(d.get("sigma_vr_mps", 0.5)),
        glint_prob=float(d.get("glint_prob", 0.02)),
        glint_scale=float(d.get("glint_scale", 8.0)),
        p_drop=float(drop.get("p_drop", d.get("p_drop", 0.08))),
        p_recover=float(drop.get("p_recover", d.get("p_recover", 0.35))),
        min_burst_frames=int(drop.get("min_burst_frames", 3)),
        max_burst_frames=int(drop.get("max_burst_frames", 20)),
        corr_time_s=float(d.get("corr_time_s", 0.5)),
    )


@dataclass
class RadarObservation:
    """Noisy radar observations aligned to a flight timeline."""

    t: np.ndarray  # (T,)
    position_true: np.ndarray  # (T, 3)
    position_meas: np.ndarray  # (T, 3) — NaN where dropped
    range_m: np.ndarray  # (T,)
    az_rad: np.ndarray  # (T,)
    el_rad: np.ndarray  # (T,)
    vr_mps: np.ndarray  # (T,) radial Doppler
    mask: np.ndarray  # (T,) bool — True = valid detection
    time_since_hit: np.ndarray  # (T,) seconds since last valid hit
    source_flight_id: str


def _gauss_markov_noise(
    n: int,
    sigma: float,
    dt: float,
    corr_time_s: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Scalar Gauss-Markov process with stationary variance ~ sigma^2."""
    alpha = np.exp(-dt / max(corr_time_s, 1e-6))
    innov_std = sigma * np.sqrt(max(1.0 - alpha**2, 1e-12))
    x = np.zeros(n, dtype=np.float64)
    x[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        x[i] = alpha * x[i - 1] + rng.normal(0.0, innov_std)
    return x


def simulate_markov_dropouts(
    n: int,
    *,
    p_drop: float,
    p_recover: float,
    min_burst_frames: int,
    max_burst_frames: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return boolean mask (True = valid). Contiguous burst dropouts.

    On each valid tick, enter a dropout burst with probability ``p_drop``.
    Burst length is drawn in ``[min_burst_frames, max_burst_frames]``, then
    optionally extended one frame at a time with probability ``1 - p_recover``
    (capped so a single burst cannot exceed ``2 * max_burst_frames``).
    """
    mask = np.ones(n, dtype=bool)
    i = 0
    while i < n:
        if rng.random() < p_drop:
            burst = int(rng.integers(min_burst_frames, max_burst_frames + 1))
            # Optional short linger, hard-capped to avoid wiping the track
            extra = 0
            max_extra = max_burst_frames
            while extra < max_extra and rng.random() > p_recover:
                extra += 1
            j = min(n, i + burst + extra)
            mask[i:j] = False
            i = j
        else:
            i += 1
    return mask


def simulate_radar(
    flight: FlightTrajectory,
    *,
    cfg: RadarConfig | None = None,
    dt: float = 0.1,
    rng: np.random.Generator | None = None,
) -> RadarObservation:
    """Project ENU ground truth through a spherical radar + dropout model."""
    cfg = cfg or RadarConfig()
    rng = rng or np.random.default_rng()
    pos = np.asarray(flight.position, dtype=np.float64)
    vel = np.asarray(flight.velocity, dtype=np.float64)
    n = len(pos)

    r, az, el = enu_to_spherical(pos[:, 0], pos[:, 1], pos[:, 2])
    # Radial unit vector in ENU
    e_hat, n_hat, u_hat = spherical_to_enu(np.ones(n), az, el)
    los = np.column_stack([e_hat, n_hat, u_hat])
    vr_true = np.sum(vel * los, axis=1)

    # Correlated measurement noise in spherical domain
    noise_r = _gauss_markov_noise(n, cfg.sigma_r_m, dt, cfg.corr_time_s, rng)
    noise_az = _gauss_markov_noise(
        n, np.deg2rad(cfg.sigma_theta_deg), dt, cfg.corr_time_s, rng
    )
    noise_el = _gauss_markov_noise(
        n, np.deg2rad(cfg.sigma_phi_deg), dt, cfg.corr_time_s, rng
    )
    noise_vr = _gauss_markov_noise(n, cfg.sigma_vr_mps, dt, cfg.corr_time_s, rng)

    # Heavy-tailed glint outliers
    glint = rng.random(n) < cfg.glint_prob
    noise_r = noise_r + glint * rng.normal(0.0, cfg.glint_scale * cfg.sigma_r_m, n)
    noise_az = noise_az + glint * rng.normal(
        0.0, cfg.glint_scale * np.deg2rad(cfg.sigma_theta_deg), n
    )

    r_m = np.maximum(r + noise_r, 0.5)
    az_m = az + noise_az
    el_m = np.clip(el + noise_el, -np.pi / 2 + 1e-3, np.pi / 2 - 1e-3)
    vr_m = vr_true + noise_vr

    east_m, north_m, up_m = spherical_to_enu(r_m, az_m, el_m)
    pos_m = np.column_stack([east_m, north_m, up_m])

    mask = simulate_markov_dropouts(
        n,
        p_drop=cfg.p_drop,
        p_recover=cfg.p_recover,
        min_burst_frames=cfg.min_burst_frames,
        max_burst_frames=cfg.max_burst_frames,
        rng=rng,
    )

    pos_out = pos_m.copy()
    pos_out[~mask] = np.nan
    r_out = r_m.copy()
    az_out = az_m.copy()
    el_out = el_m.copy()
    vr_out = vr_m.copy()
    r_out[~mask] = np.nan
    az_out[~mask] = np.nan
    el_out[~mask] = np.nan
    vr_out[~mask] = np.nan

    # Time since last valid hit
    tsh = np.zeros(n, dtype=np.float64)
    last = -1e9
    for i in range(n):
        if mask[i]:
            last = flight.t[i]
            tsh[i] = 0.0
        else:
            tsh[i] = flight.t[i] - last

    return RadarObservation(
        t=flight.t.copy(),
        position_true=pos.copy(),
        position_meas=pos_out,
        range_m=r_out,
        az_rad=az_out,
        el_rad=el_out,
        vr_mps=vr_out,
        mask=mask,
        time_since_hit=tsh,
        source_flight_id=flight.source_flight_id,
    )
