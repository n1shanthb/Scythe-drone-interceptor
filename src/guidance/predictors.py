"""Target-path predictors for closed-loop guidance (CV / CA / IMM / classical / seq)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.guidance.laws import PredictorFn, cv_predictor
from src.utils.coords import target_body_frame

# Optional richer return: (absolute_path Hx3, std Hx3 | None)
RichPredictResult = tuple[np.ndarray, np.ndarray | None]
RichPredictorFn = Callable[[np.ndarray, np.ndarray, np.ndarray], RichPredictResult]


def ca_predictor(horizon: int = 20, dt: float = 0.1) -> PredictorFn:
    """Constant-acceleration rollout using last two history samples."""

    def _predict(pos: np.ndarray, vel: np.ndarray, hist: np.ndarray) -> np.ndarray:
        a = np.zeros(3)
        if hist is not None and len(hist) >= 3:
            v1 = (hist[-1] - hist[-2]) / dt
            v0 = (hist[-2] - hist[-3]) / dt
            a = (v1 - v0) / dt
            a_n = float(np.linalg.norm(a))
            if a_n > 25.0:
                a = a * (25.0 / a_n)
            vel = v1
        steps = np.arange(1, horizon + 1, dtype=np.float64)[:, None]
        t = steps * dt
        return pos.reshape(1, 3) + vel.reshape(1, 3) * t + 0.5 * a.reshape(1, 3) * (t**2)

    return _predict


def weave_aware_predictor(horizon: int = 20, dt: float = 0.1, period_s: float = 2.5) -> PredictorFn:
    """CV plus a small lateral weave prior (helps lead-point vs pure pursuit demos)."""

    def _predict(pos: np.ndarray, vel: np.ndarray, hist: np.ndarray) -> np.ndarray:
        base = cv_predictor(horizon, dt)(pos, vel, hist)
        speed = float(np.linalg.norm(vel)) + 1e-6
        fwd = vel / speed
        lat = np.array([-fwd[1], fwd[0], 0.0])
        ln = float(np.linalg.norm(lat))
        if ln > 1e-6:
            lat = lat / ln
            amp = min(8.0, 0.15 * speed)
            for k in range(horizon):
                base[k] = base[k] + amp * np.sin(2.0 * np.pi * (k + 1) * dt / period_s) * lat
        return base

    return _predict


def build_live_features(
    hist: np.ndarray,
    vel: np.ndarray,
    *,
    L: int = 30,
    dt: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build body-frame window features matching training FEATURE_NAMES layout.

    Returns
    -------
    x : (1, L, 12)
    mask : (1, L)
    origin : (3,) last absolute ENU position
    R : (3, 3) world→body rotation (body→world via ``disp @ R``)
    """
    h = np.asarray(hist, dtype=np.float64).reshape(-1, 3)
    if len(h) == 0:
        h = np.asarray(vel, dtype=np.float64).reshape(1, 3) * 0.0
    if len(h) < L:
        pad = np.repeat(h[:1], L - len(h), axis=0)
        h = np.concatenate([pad, h], axis=0)
    else:
        h = h[-L:]

    hist_vel = np.zeros_like(h)
    hist_vel[1:] = (h[1:] - h[:-1]) / max(dt, 1e-9)
    hist_vel[0] = hist_vel[1] if L > 1 else np.asarray(vel, dtype=np.float64).reshape(3)
    # Prefer measured current velocity on the last tick
    hist_vel[-1] = np.asarray(vel, dtype=np.float64).reshape(3)

    local_pos, R, _ = target_body_frame(h, hist_vel[-1])
    local_vel = hist_vel @ R.T

    r = np.linalg.norm(h, axis=1)
    r_max = max(float(np.max(r)), 1.0)
    r_norm = r / r_max
    # Approximate radial velocity and elevation from absolute ENU
    r_safe = np.maximum(r, 1e-6)
    vr = np.sum(h * hist_vel, axis=1) / r_safe
    el = np.arctan2(h[:, 2], np.linalg.norm(h[:, :2], axis=1) + 1e-9)
    mask = np.ones(L, dtype=np.float64)
    dt_gap = np.zeros(L, dtype=np.float64)

    x = np.column_stack(
        [
            local_pos[:, 0],
            local_pos[:, 1],
            local_pos[:, 2],
            local_vel[:, 0],
            local_vel[:, 1],
            local_vel[:, 2],
            r_norm,
            vr,
            mask,
            dt_gap,
            np.sin(el),
            np.cos(el),
        ]
    ).astype(np.float32)
    origin = h[-1].copy()
    return x[None, ...], mask[None, ...].astype(np.float32), origin, R


def body_disp_to_world(disp_body: np.ndarray, origin: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Map body-frame displacements (H,3) to absolute ENU (H,3)."""
    return origin.reshape(1, 3) + np.asarray(disp_body, dtype=np.float64) @ R


def imm_predictor(horizon: int = 20, dt: float = 0.1) -> PredictorFn:
    """Live IMM-EKF displacement forecast on absolute position history."""
    from src.models.kalman_imm import IMMConfig, imm_predict_window

    cfg = IMMConfig(dt=dt)

    def _predict(pos: np.ndarray, vel: np.ndarray, hist: np.ndarray) -> np.ndarray:
        h = np.asarray(hist, dtype=np.float64).reshape(-1, 3)
        if len(h) == 0:
            h = np.asarray(pos, dtype=np.float64).reshape(1, 3)
        mask = np.ones(len(h), dtype=bool)
        disp = imm_predict_window(h, mask, horizon=horizon, dt=dt, cfg=cfg)
        return np.asarray(pos, dtype=np.float64).reshape(1, 3) + disp

    return _predict


def try_load_classical_predictor(
    artifacts_dir: str | Path,
    name: str = "xgboost",
    horizon: int = 20,
    dt: float = 0.1,
    *,
    fallback_cv: bool = False,
) -> PredictorFn | None:
    """Load a ClassicalBundle if present; else return None (or CV if fallback_cv)."""
    path = Path(artifacts_dir) / f"classical_{name}.joblib"
    if not path.exists():
        if fallback_cv:
            return cv_predictor(horizon=horizon, dt=dt)
        return None
    try:
        from src.models.classical import ClassicalBundle

        bundle: ClassicalBundle = ClassicalBundle.load(str(path))
    except Exception:  # noqa: BLE001
        if fallback_cv:
            return cv_predictor(horizon=horizon, dt=dt)
        return None

    L = 30

    def _predict(pos: np.ndarray, vel: np.ndarray, hist: np.ndarray) -> np.ndarray:
        x, mask, origin, R = build_live_features(hist, vel, L=L, dt=dt)
        disp_body = bundle.predict_future(x, mask)[0]  # (H,3) body-frame
        path = body_disp_to_world(disp_body[:horizon], origin, R)
        # Snap first step relative to current measured pos if hist end drifted
        if np.linalg.norm(origin - np.asarray(pos, dtype=np.float64)) > 1e-6:
            path = path - origin.reshape(1, 3) + np.asarray(pos, dtype=np.float64).reshape(1, 3)
        return path

    return _predict


def try_load_seq_predictor(
    artifacts_dir: str | Path,
    name: str,
    horizon: int = 20,
    dt: float = 0.1,
    config: dict[str, Any] | None = None,
) -> RichPredictorFn | None:
    """Load a Residual GRU / Causal TCN / Micro-Transformer checkpoint for live stepping.

    Returns a rich predictor ``(path, std|None)``. ``None`` if artifact missing/unloadable.
    """
    key = name.lower().replace("-", "_")
    aliases = {
        "gru": "gru",
        "residual_gru": "gru",
        "seq_gru": "gru",
        "tcn": "tcn",
        "causal_tcn": "tcn",
        "seq_tcn": "tcn",
        "transformer": "transformer",
        "micro_transformer": "transformer",
        "seq_transformer": "transformer",
    }
    model_key = aliases.get(key)
    if model_key is None:
        return None

    path = Path(artifacts_dir) / f"seq_{model_key}.pt"
    if not path.exists():
        return None

    try:
        import torch

        from src.models.seq_common import SeqTrainConfig, load_checkpoint
        from src.models.seq_train import build_seq_model
        from src.utils.io import load_yaml
    except Exception:  # noqa: BLE001
        return None

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        meta = ckpt.get("meta", {}) or {}
        sc = meta.get("seq_cfg", {}) or {}
        seq_cfg = SeqTrainConfig(
            input_dim=int(sc.get("input_dim", 12)),
            history_len=int(sc.get("history_len", 30)),
            horizon=int(sc.get("horizon", horizon)),
            hidden=int(sc.get("hidden", 128)),
            dropout=float(sc.get("dropout", 0.1)),
            num_regimes=int(sc.get("num_regimes", 5)),
        )
        cfg = config
        if cfg is None:
            # Prefer repo default so architecture matches training
            root = Path(__file__).resolve().parents[2]
            cfg_path = root / "configs" / "default.yaml"
            cfg = load_yaml(cfg_path).get("models", {}) if cfg_path.exists() else {}
        model = build_seq_model(model_key, cfg, seq_cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        device = torch.device("cpu")
        model.to(device)
    except Exception:  # noqa: BLE001
        return None

    L = int(seq_cfg.history_len)
    H = int(seq_cfg.horizon)

    @torch.no_grad()
    def _predict(pos: np.ndarray, vel: np.ndarray, hist: np.ndarray) -> RichPredictResult:
        x, mask, origin, R = build_live_features(hist, vel, L=L, dt=dt)
        xt = torch.from_numpy(x).to(device)
        mt = torch.from_numpy(mask).to(device)
        out = model(xt, mt)
        disp = out["traj"][0].detach().cpu().numpy().astype(np.float64)  # (H,3) body
        path = body_disp_to_world(disp[:horizon], origin, R)
        if np.linalg.norm(origin - np.asarray(pos, dtype=np.float64)) > 1e-6:
            path = path - origin.reshape(1, 3) + np.asarray(pos, dtype=np.float64).reshape(1, 3)
        std = None
        if "log_std" in out and out["log_std"] is not None:
            # Isotropic-ish world std: rotate per-axis body std magnitudes (approx)
            log_std = out["log_std"][0].detach().cpu().numpy().astype(np.float64)
            sig_body = np.exp(log_std[:horizon])
            # Map axis-aligned body std to world via |R| mixing (conservative)
            std = np.abs(sig_body @ np.abs(R))
        return path, std

    return _predict


def artifact_available(artifacts_dir: str | Path, name: str) -> bool:
    """True if the named predictor can be constructed for live closed-loop use."""
    key = name.lower().replace("-", "_")
    art = Path(artifacts_dir)
    if key in ("cv", "constant_velocity", "ca", "constant_acceleration", "imm", "imm_ekf", "kalman"):
        return True
    if key in ("xgboost", "random_forest", "svm") or key.startswith("classical_"):
        model = key.replace("classical_", "")
        return (art / f"classical_{model}.joblib").exists()
    if key in ("gru", "residual_gru", "seq_gru"):
        return (art / "seq_gru.pt").exists()
    if key in ("tcn", "causal_tcn", "seq_tcn"):
        return (art / "seq_tcn.pt").exists()
    if key in ("transformer", "micro_transformer", "seq_transformer"):
        return (art / "seq_transformer.pt").exists()
    return False


def list_available_predictors(artifacts_dir: str | Path) -> list[str]:
    """Ordered UI list: always-on kinematics + artifacts that exist on disk."""
    art = Path(artifacts_dir)
    ordered = [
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
    return [k for k in ordered if artifact_available(art, k)]


def make_predictor(name: str, **kwargs: Any) -> PredictorFn:
    key = name.lower().replace("-", "_")
    horizon = int(kwargs.get("horizon", 20))
    dt = float(kwargs.get("dt", 0.1))
    art = kwargs.get("artifacts_dir", "artifacts")
    allow_fallback = bool(kwargs.get("allow_fallback", True))

    if key in ("cv", "constant_velocity"):
        return cv_predictor(horizon=horizon, dt=dt)
    if key in ("ca", "constant_acceleration"):
        return ca_predictor(horizon=horizon, dt=dt)
    if key in ("weave", "weave_aware"):
        return weave_aware_predictor(horizon=horizon, dt=dt)
    if key in ("imm", "imm_ekf", "kalman"):
        return imm_predictor(horizon=horizon, dt=dt)
    if key.startswith("classical_") or key in ("xgboost", "random_forest", "svm"):
        model = key.replace("classical_", "")
        pred = try_load_classical_predictor(
            art, name=model, horizon=horizon, dt=dt, fallback_cv=False
        )
        if pred is None:
            if allow_fallback:
                return cv_predictor(horizon=horizon, dt=dt)
            raise FileNotFoundError(f"Classical artifact missing for '{model}' under {art}")
        return pred
    if key in (
        "gru",
        "residual_gru",
        "seq_gru",
        "tcn",
        "causal_tcn",
        "seq_tcn",
        "transformer",
        "micro_transformer",
        "seq_transformer",
    ):
        rich = try_load_seq_predictor(
            art, key, horizon=horizon, dt=dt, config=kwargs.get("model_cfg")
        )
        if rich is None:
            if allow_fallback:
                return cv_predictor(horizon=horizon, dt=dt)
            raise FileNotFoundError(f"Sequence checkpoint missing/unloadable for '{key}' under {art}")

        def _path_only(pos: np.ndarray, vel: np.ndarray, hist: np.ndarray) -> np.ndarray:
            path, _std = rich(pos, vel, hist)
            return path

        return _path_only
    raise ValueError(f"Unknown predictor: {name}")


def make_rich_predictor(name: str, **kwargs: Any) -> RichPredictorFn:
    """UI/closed-loop helper that never silently aliases to another family.

    Raises FileNotFoundError / ValueError if the requested model cannot be wired.
    """
    key = name.lower().replace("-", "_")
    horizon = int(kwargs.get("horizon", 20))
    dt = float(kwargs.get("dt", 0.1))
    art = Path(kwargs.get("artifacts_dir", "artifacts"))

    if key in ("cv", "constant_velocity"):
        base = cv_predictor(horizon=horizon, dt=dt)
        return lambda p, v, h: (base(p, v, h), None)
    if key in ("ca", "constant_acceleration"):
        base = ca_predictor(horizon=horizon, dt=dt)
        return lambda p, v, h: (base(p, v, h), None)
    if key in ("imm", "imm_ekf", "kalman"):
        base = imm_predictor(horizon=horizon, dt=dt)
        return lambda p, v, h: (base(p, v, h), None)
    if key in ("xgboost", "random_forest", "svm") or key.startswith("classical_"):
        model = key.replace("classical_", "")
        path = art / f"classical_{model}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Missing classical artifact: {path}")
        pred = try_load_classical_predictor(art, name=model, horizon=horizon, dt=dt, fallback_cv=False)
        if pred is None:
            raise RuntimeError(f"Failed to load classical predictor from {path}")
        return lambda p, v, h: (pred(p, v, h), None)
    if key in (
        "gru",
        "residual_gru",
        "seq_gru",
        "tcn",
        "causal_tcn",
        "seq_tcn",
        "transformer",
        "micro_transformer",
        "seq_transformer",
    ):
        rich = try_load_seq_predictor(
            art, key, horizon=horizon, dt=dt, config=kwargs.get("model_cfg")
        )
        if rich is None:
            raise FileNotFoundError(f"Sequence model '{key}' not available under {art}")
        return rich
    raise ValueError(f"Unknown predictor: {name}")
