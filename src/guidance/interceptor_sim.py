"""Cached engagement episode playback for the tactical UI.

Precomputes full telemetry once per (scenario, predictor, guidance, radar, kill_r)
so Streamlit scrubbers never re-simulate on every slider drag.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.guidance.dynamics import (
    DEFAULT_LAUNCH_ORIGIN_ENU,
    InterceptorConfig,
    InterceptorState,
    launch_state,
    step_interceptor,
)
from src.guidance.engagement import EngagementConfig, _resample_path
from src.guidance.laws import make_guidance
from src.guidance.metrics import miss_distance
from src.guidance.predictors import list_available_predictors, make_rich_predictor
from src.utils.io import load_yaml

# Keep recording target/interceptor after kill so the UI can play wreckage fall.
POST_HIT_HOLD_S = 2.5

ROOT = Path(__file__).resolve().parents[2]

REGIME_OPTIONS = [
    "Cruise_Approach",
    "Hover_Loiter",
    "Evasive_Jink",
    "FixedWing_Glide",
    "Terminal_Dive",
]

# Full catalog; UI filters via available_predictor_options() against on-disk artifacts.
PREDICTOR_OPTIONS = [
    "cv",
    "ca",
    "imm_ekf",
    "xgboost",
    "random_forest",
    "svm",
    "gru",
    "tcn",
    "transformer",
]


def available_predictor_options(artifacts_dir: Path | str | None = None) -> list[str]:
    """Predictors that are honestly wired for live closed-loop stepping."""
    return list_available_predictors(Path(artifacts_dir or ROOT / "artifacts"))

GUIDANCE_OPTIONS = [
    "pure_pursuit",
    "apn",
    "predictive_lead",
]

RADAR_PRESETS = {
    "Clean": {"pos_noise_sigma_m": 0.0, "vel_noise_sigma_mps": 0.0, "dropout_prob": 0.0},
    "Harsh": {"pos_noise_sigma_m": 6.0, "vel_noise_sigma_mps": 1.5, "dropout_prob": 0.15},
}


@dataclass
class Episode:
    """Precomputed engagement telemetry for smooth UI playback."""

    t: np.ndarray  # (T,) seconds
    target_true: np.ndarray  # (T, 3)
    target_vel: np.ndarray  # (T, 3)
    radar_obs: np.ndarray  # (T, 3)
    radar_valid: np.ndarray  # (T,) bool — False on dropout
    interceptor: np.ndarray  # (T, 3)
    interceptor_vel: np.ndarray  # (T, 3)
    predicted: np.ndarray  # (T, H, 3) absolute predicted path at each step
    interceptor_acc: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    predicted_std: np.ndarray | None = None  # (T, H, 3) model σ if available
    range_m: np.ndarray = field(default_factory=lambda: np.zeros(0))
    closing_mps: np.ndarray = field(default_factory=lambda: np.zeros(0))
    hit: bool = False
    miss_m: float = 0.0
    closest_idx: int = 0
    kill_radius_m: float = 3.5
    protected_dome_m: float = 50.0
    launch_range_m: float = 600.0
    time_to_intercept_s: float | None = None
    reason: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    inference_latency_ms: float = 0.0
    launch_origin: np.ndarray = field(
        default_factory=lambda: DEFAULT_LAUNCH_ORIGIN_ENU.copy()
    )

    @property
    def n_frames(self) -> int:
        return int(len(self.t))

    @property
    def has_uncertainty(self) -> bool:
        return self.predicted_std is not None and np.any(np.isfinite(self.predicted_std))

    def frame(self, idx: int) -> dict[str, Any]:
        i = int(np.clip(idx, 0, self.n_frames - 1))
        out = {
            "idx": i,
            "t": float(self.t[i]),
            "target_true": self.target_true[: i + 1],
            "target_vel_now": self.target_vel[i],
            "radar_obs": self.radar_obs[: i + 1],
            "radar_valid": self.radar_valid[: i + 1],
            "interceptor": self.interceptor[: i + 1],
            "interceptor_vel_now": self.interceptor_vel[i],
            "interceptor_acc_now": (
                self.interceptor_acc[i]
                if len(self.interceptor_acc) > i
                else np.zeros(3)
            ),
            "predicted_now": self.predicted[i],
            "predicted_std_now": None
            if self.predicted_std is None
            else self.predicted_std[i],
            "range_m": float(self.range_m[i]),
            "closing_mps": float(self.closing_mps[i]),
            "miss_so_far": float(np.min(self.range_m[: i + 1])),
            "hit": bool(self.hit and i >= self.closest_idx and self.miss_m <= self.kill_radius_m),
            "status": (
                "HIT"
                if self.hit and i >= self.closest_idx
                else ("MISS" if i >= self.n_frames - 1 and not self.hit else "TRACKING")
            ),
        }
        return out


def build_inbound_scenario(
    regime: str,
    *,
    seed: int = 0,
    duration_s: float = 16.0,
    dt: float = 0.1,
) -> np.ndarray:
    """Inbound ENU path aimed at the defended origin for a named regime."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration_s + 1e-9, dt)
    azimuth = float(rng.uniform(0.0, 2.0 * np.pi))
    elev = float(rng.uniform(0.06, 0.22))
    r0 = float(rng.uniform(450.0, 600.0))
    key = regime.lower().replace("-", "_")
    if "hover" in key:
        speed = float(rng.uniform(8.0, 14.0))
    elif "fixed" in key or "glide" in key:
        speed = float(rng.uniform(28.0, 38.0))
        elev = float(rng.uniform(0.02, 0.12))
    elif "dive" in key or "terminal" in key:
        speed = float(rng.uniform(22.0, 32.0))
        elev = float(rng.uniform(0.15, 0.35))
    elif "evasive" in key or "jink" in key:
        speed = float(rng.uniform(18.0, 28.0))
    else:  # cruise
        speed = float(rng.uniform(18.0, 28.0))

    u = np.array(
        [np.cos(azimuth) * np.cos(elev), np.sin(azimuth) * np.cos(elev), np.sin(elev)],
        dtype=np.float64,
    )
    start = u * r0
    path = np.zeros((len(t), 3), dtype=np.float64)
    for k, tk in enumerate(t):
        p = start - u * speed * tk
        if "evasive" in key or "jink" in key:
            lat = np.array([-u[1], u[0], 0.0])
            ln = float(np.linalg.norm(lat)) + 1e-9
            lat = lat / ln
            p = p + lat * 14.0 * np.sin(2.0 * np.pi * tk / 2.5)
        if "dive" in key or "terminal" in key:
            p[2] = max(8.0, p[2] - 5.0 * tk)
        if "hover" in key:
            # Slow inbound drift with light station-keeping noise
            alpha = min(tk / max(duration_s, 1e-6), 1.0)
            p = start * (1.0 - 0.55 * alpha)
            p = p + rng.normal(0.0, 0.35, size=3)
            p[2] = max(25.0, float(p[2]))
        if "fixed" in key or "glide" in key:
            p[2] = max(12.0, float(start[2] - 1.5 * tk))
        path[k] = p
    path[:, 2] = np.clip(path[:, 2], 8.0, None)
    return path


def _predictor_for_ui(
    name: str,
    artifacts_dir: Path,
    horizon: int = 20,
    dt: float = 0.1,
    model_cfg: dict[str, Any] | None = None,
):
    """Load the real selected model — never silently alias to another family."""
    return make_rich_predictor(
        name,
        horizon=horizon,
        dt=dt,
        artifacts_dir=artifacts_dir,
        model_cfg=model_cfg,
    )


def run_episode(
    *,
    regime: str = "Cruise_Approach",
    predictor: str = "cv",
    guidance: str = "predictive_lead",
    radar: str = "Clean",
    kill_radius_m: float = 3.5,
    seed: int = 0,
    config_path: Path | str | None = None,
    artifacts_dir: Path | str | None = None,
) -> Episode:
    """Simulate one engagement and return full telemetry arrays."""
    artifacts_dir = Path(artifacts_dir or ROOT / "artifacts")
    cfg_yaml = load_yaml(config_path or ROOT / "configs" / "default.yaml")
    icfg = cfg_yaml.get("interceptor", {})
    dt_tgt = float(cfg_yaml.get("frames", {}).get("dt", 0.1))
    radar_key = "Harsh" if str(radar).lower().startswith("harsh") else "Clean"
    noise = RADAR_PRESETS[radar_key]

    eng = EngagementConfig(
        kill_radius_m=float(kill_radius_m),
        launch_range_m=float(icfg.get("launch_range_m", 600.0)),
        protected_dome_m=float(icfg.get("protected_dome_m", 50.0)),
        max_flight_time_s=float(icfg.get("max_flight_time_s", 25.0)),
        interceptor=InterceptorConfig(
            v_max_mps=float(icfg.get("v_max_mps", 55.0)),
            a_max_g=float(icfg.get("a_max_g", 8.0)),
            actuator_tau_s=float(icfg.get("actuator_tau_s", 0.12)),
            physics_dt=float(icfg.get("physics_dt", 0.05)),
            boost_duration_s=float(icfg.get("boost_duration_s", 0.45)),
            boost_accel_mps2=float(icfg.get("boost_accel_mps2", 95.0)),
            pitch_over_duration_s=float(icfg.get("pitch_over_duration_s", 0.85)),
            launch_elev_deg=float(icfg.get("launch_elev_deg", 62.0)),
        ),
        pos_noise_sigma_m=float(noise["pos_noise_sigma_m"]),
        vel_noise_sigma_mps=float(noise["vel_noise_sigma_mps"]),
        dropout_prob=float(noise["dropout_prob"]),
    )

    truth = build_inbound_scenario(regime, seed=seed, dt=dt_tgt)
    guidance_law = make_guidance(
        guidance,
        v_cmd=eng.interceptor.v_max_mps,
        v_int=eng.interceptor.v_max_mps,
    )
    model_cfg = cfg_yaml.get("models", {})
    predictor_fn = _predictor_for_ui(
        predictor,
        artifacts_dir,
        horizon=20,
        dt=dt_tgt,
        model_cfg=model_cfg,
    )

    rng = np.random.default_rng(seed)
    dt = eng.interceptor.physics_dt
    truth_hi = _resample_path(truth, dt_tgt, dt)
    tgt_vel = np.gradient(truth_hi, dt, axis=0)
    asset_origin = np.zeros(3)
    launch_origin = DEFAULT_LAUNCH_ORIGIN_ENU.copy()
    ranges0 = np.linalg.norm(truth_hi - asset_origin.reshape(1, 3), axis=1)
    enter = np.where(ranges0 <= eng.launch_range_m)[0]
    if len(enter) == 0:
        T = len(truth_hi)
        return Episode(
            t=np.arange(T) * dt,
            target_true=truth_hi,
            target_vel=tgt_vel,
            radar_obs=truth_hi.copy(),
            radar_valid=np.ones(T, dtype=bool),
            interceptor=np.zeros((T, 3)),
            interceptor_vel=np.zeros((T, 3)),
            interceptor_acc=np.zeros((T, 3)),
            predicted=np.repeat(truth_hi[:, None, :], 20, axis=1),
            range_m=ranges0,
            closing_mps=np.zeros(T),
            hit=False,
            miss_m=float(np.min(ranges0)),
            closest_idx=int(np.argmin(ranges0)),
            kill_radius_m=eng.kill_radius_m,
            protected_dome_m=eng.protected_dome_m,
            launch_range_m=eng.launch_range_m,
            time_to_intercept_s=None,
            reason="never_in_launch_range",
            meta={"regime": regime, "predictor": predictor, "guidance": guidance, "radar": radar_key},
            launch_origin=launch_origin,
        )

    t0 = int(enter[0])
    state = launch_state(truth_hi[t0], launch_origin=launch_origin, cfg=eng.interceptor)
    max_steps = int(eng.max_flight_time_s / dt)
    post_hit_steps = int(POST_HIT_HOLD_S / dt)

    ts, trues, vels, obs_list, valid, ints, int_vels, int_accs = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    preds: list[np.ndarray] = []
    pred_stds: list[np.ndarray | None] = []
    rngs: list[float] = []
    closes: list[float] = []
    last_obs_pos = truth_hi[t0].copy()
    last_obs_vel = tgt_vel[t0].copy()
    hist = [last_obs_pos.copy()]
    hit = False
    t_hit = None
    closest_idx = 0
    reason = "timeout"
    lat_ms_acc = 0.0
    n_pred = 0
    # Run ML predictors at radar cadence (dt_tgt ≈ 0.1 s); hold between ticks.
    pred_stride = max(1, int(round(dt_tgt / max(dt, 1e-9))))
    last_pred = np.repeat(last_obs_pos.reshape(1, 3), 20, axis=0)
    last_pred_std: np.ndarray | None = None
    post_hit_left = -1
    wreck_pos = truth_hi[t0].copy()
    wreck_vel = tgt_vel[t0].copy()

    for k in range(max_steps):
        ti = min(t0 + k, len(truth_hi) - 1)
        if hit and post_hit_left >= 0:
            # Ballistic flaming wreckage after proximity kill.
            wreck_vel = wreck_vel + np.array([0.0, 0.0, -9.80665]) * dt
            wreck_pos = wreck_pos + wreck_vel * dt
            if wreck_pos[2] < 0.5:
                wreck_pos[2] = 0.5
                wreck_vel *= 0.0
            true_pos = wreck_pos.copy()
            true_vel = wreck_vel.copy()
            obs_pos = true_pos.copy()
            obs_vel = true_vel.copy()
            is_valid = False
            # Freeze spent interceptor at kill point.
            a_cmd = np.zeros(3)
            state = InterceptorState(
                position=state.position.copy(),
                velocity=np.zeros(3),
                accel=np.zeros(3),
                flight_time_s=state.flight_time_s + dt,
                boost_dir=state.boost_dir,
            )
            pred = last_pred
            pred_std = last_pred_std
        else:
            true_pos = truth_hi[ti]
            true_vel = tgt_vel[ti]
            dropped = rng.random() < eng.dropout_prob
            if dropped:
                obs_pos, obs_vel = last_obs_pos, last_obs_vel
                is_valid = False
            else:
                obs_pos = true_pos + rng.normal(0.0, eng.pos_noise_sigma_m, size=3)
                obs_vel = true_vel + rng.normal(0.0, eng.vel_noise_sigma_mps, size=3)
                last_obs_pos, last_obs_vel = obs_pos.copy(), obs_vel.copy()
                is_valid = True
            hist.append(obs_pos.copy())
            if len(hist) > 40:
                hist = hist[-40:]

            if k % pred_stride == 0:
                t_inf0 = time.perf_counter()
                rich = predictor_fn(obs_pos, obs_vel, np.stack(hist))
                lat_ms_acc += (time.perf_counter() - t_inf0) * 1000.0
                n_pred += 1
                if isinstance(rich, tuple):
                    pred, pred_std = rich
                else:
                    pred, pred_std = rich, None
                pred = np.asarray(pred, dtype=np.float64)
                if pred.ndim == 2 and pred.shape[0] >= 1 and np.linalg.norm(pred[0]) < 5.0:
                    pred = obs_pos.reshape(1, 3) + pred
                if pred_std is not None:
                    pred_std = np.asarray(pred_std, dtype=np.float64)
                last_pred = pred
                last_pred_std = pred_std
            else:
                pred = last_pred
                pred_std = last_pred_std

            a_cmd = guidance_law(
                state.position,
                state.velocity,
                obs_pos,
                obs_vel,
                predicted_path=pred,
                dt=dt,
            )
            state = step_interceptor(state, a_cmd, cfg=eng.interceptor)

        rel = true_pos - state.position
        r = float(np.linalg.norm(rel))
        v_rel = true_vel - state.velocity
        closing = float(-np.dot(v_rel, rel / (r + 1e-9)))

        ts.append(k * dt)
        trues.append(true_pos.copy())
        vels.append(true_vel.copy())
        obs_list.append(obs_pos.copy())
        valid.append(is_valid)
        ints.append(state.position.copy())
        int_vels.append(state.velocity.copy())
        int_accs.append(state.accel.copy())
        # pad/truncate pred to H=20
        H = 20
        if len(pred) < H:
            pad = np.repeat(pred[-1:], H - len(pred), axis=0)
            pred = np.concatenate([pred, pad], axis=0)
        preds.append(pred[:H].copy())
        if pred_std is None:
            pred_stds.append(None)
        else:
            if len(pred_std) < H:
                pad_s = np.repeat(pred_std[-1:], H - len(pred_std), axis=0)
                pred_std = np.concatenate([pred_std, pad_s], axis=0)
            pred_stds.append(pred_std[:H].copy())
        rngs.append(r)
        closes.append(closing)

        if hit and post_hit_left >= 0:
            post_hit_left -= 1
            if post_hit_left < 0:
                break
            continue

        if r <= eng.kill_radius_m and not hit:
            hit = True
            t_hit = k * dt
            closest_idx = k
            reason = "kill"
            wreck_pos = true_pos.copy()
            wreck_vel = true_vel.copy() * 0.55 + np.array(
                [rng.normal(0, 4), rng.normal(0, 4), rng.uniform(2, 8)]
            )
            post_hit_left = post_hit_steps
            continue
        if float(np.linalg.norm(true_pos - asset_origin)) <= eng.protected_dome_m and not hit:
            reason = "asset_breached"
            break
        if ti >= len(truth_hi) - 1:
            reason = "target_path_ended"
            break

    target_arr = np.stack(trues)
    int_arr = np.stack(ints)
    range_arr = np.asarray(rngs, dtype=np.float64)
    if not hit:
        closest_idx = int(np.argmin(range_arr))
    miss = float(miss_distance(int_arr[: closest_idx + 1], target_arr[: closest_idx + 1]))
    if any(s is not None for s in pred_stds):
        H = 20
        std_stack = np.stack(
            [
                (s if s is not None else np.full((H, 3), np.nan, dtype=np.float64))
                for s in pred_stds
            ]
        )
    else:
        std_stack = None
    return Episode(
        t=np.asarray(ts, dtype=np.float64),
        target_true=target_arr,
        target_vel=np.stack(vels),
        radar_obs=np.stack(obs_list),
        radar_valid=np.asarray(valid, dtype=bool),
        interceptor=int_arr,
        interceptor_vel=np.stack(int_vels),
        interceptor_acc=np.stack(int_accs),
        predicted=np.stack(preds),
        predicted_std=std_stack,
        range_m=range_arr,
        closing_mps=np.asarray(closes, dtype=np.float64),
        hit=hit,
        miss_m=miss,
        closest_idx=closest_idx,
        kill_radius_m=eng.kill_radius_m,
        protected_dome_m=eng.protected_dome_m,
        launch_range_m=eng.launch_range_m,
        time_to_intercept_s=t_hit,
        reason=reason,
        meta={
            "regime": regime,
            "predictor": predictor,
            "guidance": guidance,
            "radar": radar_key,
            "seed": seed,
            "predictor_wired": True,
            "launch_origin_enu": launch_origin.tolist(),
        },
        inference_latency_ms=float(lat_ms_acc / max(n_pred, 1)),
        launch_origin=launch_origin,
    )


def _cache_key(**kwargs: Any) -> str:
    blob = json.dumps(kwargs, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def get_or_cache_episode(
    *,
    regime: str,
    predictor: str,
    guidance: str,
    radar: str,
    kill_radius_m: float,
    seed: int = 0,
    cache_dir: Path | str | None = None,
    force: bool = False,
    **kwargs: Any,
) -> Episode:
    """Load a cached episode NPZ or simulate and persist it."""
    cache_dir = Path(cache_dir or ROOT / "artifacts" / "episodes")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(
        regime=regime,
        predictor=predictor,
        guidance=guidance,
        radar=radar,
        kill_radius_m=float(kill_radius_m),
        seed=int(seed),
        cache_v=4,  # boost/pitch-over + interceptor_acc + post-hit wreckage
    )
    path = cache_dir / f"ep_{key}.npz"
    meta_path = cache_dir / f"ep_{key}.json"
    if path.exists() and meta_path.exists() and not force:
        data = np.load(path, allow_pickle=False)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pstd = data["predicted_std"] if "predicted_std" in data.files else None
        iacc = (
            data["interceptor_acc"]
            if "interceptor_acc" in data.files
            else np.zeros_like(data["interceptor_vel"])
        )
        launch_o = np.asarray(
            meta.get("launch_origin", DEFAULT_LAUNCH_ORIGIN_ENU.tolist()),
            dtype=np.float64,
        )
        return Episode(
            t=data["t"],
            target_true=data["target_true"],
            target_vel=data["target_vel"],
            radar_obs=data["radar_obs"],
            radar_valid=data["radar_valid"].astype(bool),
            interceptor=data["interceptor"],
            interceptor_vel=data["interceptor_vel"],
            interceptor_acc=iacc,
            predicted=data["predicted"],
            predicted_std=None if pstd is None else pstd,
            range_m=data["range_m"],
            closing_mps=data["closing_mps"],
            hit=bool(meta["hit"]),
            miss_m=float(meta["miss_m"]),
            closest_idx=int(meta["closest_idx"]),
            kill_radius_m=float(meta["kill_radius_m"]),
            protected_dome_m=float(meta["protected_dome_m"]),
            launch_range_m=float(meta["launch_range_m"]),
            time_to_intercept_s=meta.get("time_to_intercept_s"),
            reason=str(meta["reason"]),
            meta=meta.get("meta", {}),
            inference_latency_ms=float(meta.get("inference_latency_ms", 0.0)),
            launch_origin=launch_o,
        )

    ep = run_episode(
        regime=regime,
        predictor=predictor,
        guidance=guidance,
        radar=radar,
        kill_radius_m=kill_radius_m,
        seed=seed,
        **kwargs,
    )
    save_kwargs: dict[str, Any] = dict(
        t=ep.t,
        target_true=ep.target_true,
        target_vel=ep.target_vel,
        radar_obs=ep.radar_obs,
        radar_valid=ep.radar_valid.astype(np.uint8),
        interceptor=ep.interceptor,
        interceptor_vel=ep.interceptor_vel,
        interceptor_acc=ep.interceptor_acc,
        predicted=ep.predicted,
        range_m=ep.range_m,
        closing_mps=ep.closing_mps,
    )
    if ep.predicted_std is not None:
        save_kwargs["predicted_std"] = ep.predicted_std
    np.savez_compressed(path, **save_kwargs)
    meta_path.write_text(
        json.dumps(
            {
                "hit": ep.hit,
                "miss_m": ep.miss_m,
                "closest_idx": ep.closest_idx,
                "kill_radius_m": ep.kill_radius_m,
                "protected_dome_m": ep.protected_dome_m,
                "launch_range_m": ep.launch_range_m,
                "time_to_intercept_s": ep.time_to_intercept_s,
                "reason": ep.reason,
                "meta": ep.meta,
                "inference_latency_ms": ep.inference_latency_ms,
                "launch_origin": np.asarray(ep.launch_origin, dtype=np.float64).tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ep


def load_benchmark_bundle(artifacts_dir: Path | str | None = None) -> dict[str, Any]:
    """Merge milestone 2/3/4 metric JSONs into one UI-friendly structure."""
    artifacts_dir = Path(artifacts_dir or ROOT / "artifacts")
    out: dict[str, Any] = {"forecast": [], "engagement": []}

    def _read(name: str) -> dict:
        p = artifacts_dir / name
        if not p.exists():
            return {}
        return json.loads(p.read_text(encoding="utf-8"))

    m2 = _read("milestone2_metrics.json")
    m3 = _read("milestone3_metrics.json")
    m4 = _read("milestone4_metrics.json")

    label = {
        "imm_ekf": "IMM-EKF",
        "xgboost": "XGBoost",
        "random_forest": "Random Forest",
        "svm": "RBF-SVM",
        "gru": "Residual GRU",
        "tcn": "Causal TCN",
        "transformer": "Micro-Transformer",
    }
    for src, blob in (("M2", m2.get("models", {})), ("M3", m3.get("models", {}))):
        for k, v in blob.items():
            out["forecast"].append(
                {
                    "milestone": src,
                    "model": label.get(k, k),
                    "ade_m": v.get("ade_m"),
                    "fde_m": v.get("fde_m"),
                    "regime_acc": v.get("regime_acc"),
                    "latency_ms": v.get("latency_ms"),
                }
            )

    for key, v in m4.get("grid", {}).items():
        parts = key.split("|")
        g, p, n = (parts + ["", "", ""])[:3]
        out["engagement"].append(
            {
                "guidance": g,
                "predictor": p,
                "radar": n,
                "hit_rate": v.get("hit_rate"),
                "mean_miss_m": v.get("mean_miss_m"),
                "median_miss_m": v.get("median_miss_m"),
                "mean_tti_s": v.get("mean_tti_s"),
            }
        )
    return out
