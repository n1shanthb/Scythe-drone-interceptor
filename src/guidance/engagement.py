"""Closed-loop engagement simulator and judge."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.guidance.dynamics import (
    InterceptorConfig,
    InterceptorState,
    launch_state,
    step_interceptor,
)
from src.guidance.laws import GuidanceLaw, PredictorFn, cv_predictor
from src.guidance.metrics import hit_rate, miss_distance


@dataclass
class EngagementConfig:
    kill_radius_m: float = 3.5
    launch_range_m: float = 600.0
    protected_dome_m: float = 50.0
    max_flight_time_s: float = 25.0
    sample_hz: float = 10.0
    guidance_hz: float = 20.0  # matches physics_dt=0.05 by default
    interceptor: InterceptorConfig = field(default_factory=InterceptorConfig)
    # Observation noise applied to target measurements used by guidance
    pos_noise_sigma_m: float = 0.0
    vel_noise_sigma_mps: float = 0.0
    dropout_prob: float = 0.0


@dataclass
class EngagementResult:
    hit: bool
    miss_m: float
    time_to_intercept_s: float | None
    interceptor_path: np.ndarray
    target_path: np.ndarray
    launched: bool
    reason: str
    meta: dict[str, Any] = field(default_factory=dict)


def _resample_path(path: np.ndarray, dt_src: float, dt_dst: float) -> np.ndarray:
    """Linear resample (T,3) path onto a new timestep."""
    if abs(dt_src - dt_dst) < 1e-12:
        return np.asarray(path, dtype=np.float64)
    t_src = np.arange(len(path)) * dt_src
    t_end = t_src[-1]
    t_dst = np.arange(0.0, t_end + 1e-9, dt_dst)
    out = np.zeros((len(t_dst), 3), dtype=np.float64)
    for d in range(3):
        out[:, d] = np.interp(t_dst, t_src, path[:, d])
    return out


def simulate_engagement(
    target_path_enu: np.ndarray,
    *,
    guidance: GuidanceLaw,
    predictor: PredictorFn | None = None,
    cfg: EngagementConfig | None = None,
    target_dt: float = 0.1,
    seed: int = 0,
    launch_origin: np.ndarray | None = None,
) -> EngagementResult:
    """Fly interceptor against a fixed ground-truth target path (open target, closed interceptor).

    Guidance only sees noisy / dropped observations (and optional predictor), never GT for commands.
    Miss distance is judged against the clean target path.
    """
    cfg = cfg or EngagementConfig()
    rng = np.random.default_rng(seed)
    predictor = predictor or cv_predictor(horizon=20, dt=target_dt)

    truth = np.asarray(target_path_enu, dtype=np.float64)
    if truth.ndim != 2 or truth.shape[1] != 3 or len(truth) < 5:
        raise ValueError("target_path_enu must be (T,3)")

    dt = cfg.interceptor.physics_dt
    truth_hi = _resample_path(truth, target_dt, dt)
    # Approximate target velocity on high-rate path
    tgt_vel = np.gradient(truth_hi, dt, axis=0)

    origin = np.zeros(3) if launch_origin is None else np.asarray(launch_origin, dtype=np.float64)
    max_steps = int(cfg.max_flight_time_s / dt)

    # Find first index where target enters launch range
    ranges = np.linalg.norm(truth_hi - origin.reshape(1, 3), axis=1)
    enter = np.where(ranges <= cfg.launch_range_m)[0]
    if len(enter) == 0:
        return EngagementResult(
            hit=False,
            miss_m=float(np.min(ranges)),
            time_to_intercept_s=None,
            interceptor_path=np.zeros((0, 3)),
            target_path=truth_hi,
            launched=False,
            reason="never_in_launch_range",
        )

    t0 = int(enter[0])
    state = launch_state(truth_hi[t0], launch_origin=origin, cfg=cfg.interceptor)
    int_path = [state.position.copy()]
    tgt_seen = [truth_hi[t0].copy()]

    last_obs_pos = truth_hi[t0].copy()
    last_obs_vel = tgt_vel[t0].copy()
    hist = [last_obs_pos.copy()]

    hit = False
    miss = float("inf")
    t_hit = None
    reason = "timeout"

    for k in range(max_steps):
        ti = min(t0 + k, len(truth_hi) - 1)
        true_pos = truth_hi[ti]
        true_vel = tgt_vel[ti]

        # Sensor observation with noise / dropout
        dropped = rng.random() < cfg.dropout_prob
        if dropped:
            obs_pos, obs_vel = last_obs_pos, last_obs_vel
        else:
            obs_pos = true_pos + rng.normal(0.0, cfg.pos_noise_sigma_m, size=3)
            obs_vel = true_vel + rng.normal(0.0, cfg.vel_noise_sigma_mps, size=3)
            last_obs_pos, last_obs_vel = obs_pos.copy(), obs_vel.copy()
        hist.append(obs_pos.copy())
        if len(hist) > 40:
            hist = hist[-40:]

        pred = predictor(obs_pos, obs_vel, np.stack(hist))
        a_cmd = guidance(
            state.position,
            state.velocity,
            obs_pos,
            obs_vel,
            predicted_path=pred,
            dt=dt,
        )
        state = step_interceptor(state, a_cmd, cfg=cfg.interceptor)
        int_path.append(state.position.copy())
        tgt_seen.append(true_pos.copy())

        d = float(np.linalg.norm(state.position - true_pos))
        miss = min(miss, d)
        # Breach of protected dome by target without hit counts as failure later
        if d <= cfg.kill_radius_m:
            hit = True
            t_hit = k * dt
            reason = "kill"
            break
        if float(np.linalg.norm(true_pos - origin)) <= cfg.protected_dome_m and not hit:
            reason = "asset_breached"
            break
        if ti >= len(truth_hi) - 1:
            reason = "target_path_ended"
            break

    ip = np.stack(int_path)
    tp = np.stack(tgt_seen)
    # Recompute miss on aligned paths
    miss = miss_distance(ip, tp)
    return EngagementResult(
        hit=hit,
        miss_m=float(miss),
        time_to_intercept_s=t_hit,
        interceptor_path=ip,
        target_path=tp,
        launched=True,
        reason=reason,
        meta={
            "steps": len(ip),
            "pos_noise": cfg.pos_noise_sigma_m,
            "dropout": cfg.dropout_prob,
        },
    )


def summarize_engagements(results: list[EngagementResult], kill_radius_m: float) -> dict[str, Any]:
    launched = [r for r in results if r.launched]
    misses = np.array([r.miss_m for r in launched], dtype=np.float64)
    hits = np.array([1.0 if r.hit else 0.0 for r in launched], dtype=np.float64)
    ttis = [r.time_to_intercept_s for r in launched if r.time_to_intercept_s is not None]
    return {
        "n_total": len(results),
        "n_launched": len(launched),
        "hit_rate": float(hits.mean()) if len(hits) else 0.0,
        "hit_rate_kill_radius": hit_rate(misses, kill_radius_m) if len(misses) else 0.0,
        "mean_miss_m": float(misses.mean()) if len(misses) else float("inf"),
        "median_miss_m": float(np.median(misses)) if len(misses) else float("inf"),
        "p90_miss_m": float(np.percentile(misses, 90)) if len(misses) else float("inf"),
        "mean_tti_s": float(np.mean(ttis)) if ttis else None,
        "reasons": {k: int(sum(1 for r in results if r.reason == k)) for k in sorted({r.reason for r in results})},
    }
