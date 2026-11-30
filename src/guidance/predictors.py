"""Target-path predictors for closed-loop guidance (CV / CA / trained models)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.guidance.laws import PredictorFn, cv_predictor


def ca_predictor(horizon: int = 20, dt: float = 0.1) -> PredictorFn:
    """Constant-acceleration rollout using last two history samples."""

    def _predict(pos: np.ndarray, vel: np.ndarray, hist: np.ndarray) -> np.ndarray:
        a = np.zeros(3)
        if hist is not None and len(hist) >= 3:
            v1 = (hist[-1] - hist[-2]) / dt
            v0 = (hist[-2] - hist[-3]) / dt
            a = (v1 - v0) / dt
            # Clip absurd finite-difference accel from noisy/dropout samples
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
        # Lateral unit in EN plane
        lat = np.array([-fwd[1], fwd[0], 0.0])
        ln = float(np.linalg.norm(lat))
        if ln > 1e-6:
            lat = lat / ln
            amp = min(8.0, 0.15 * speed)
            for k in range(horizon):
                base[k] = base[k] + amp * np.sin(2 * np.pi * (k + 1) * dt / period_s) * lat
        return base

    return _predict


def try_load_classical_predictor(
    artifacts_dir: str | Path,
    name: str = "xgboost",
    horizon: int = 20,
    dt: float = 0.1,
) -> PredictorFn | None:
    """Load a ClassicalBundle if present; else return None."""
    path = Path(artifacts_dir) / f"classical_{name}.joblib"
    if not path.exists():
        return None
    try:
        import joblib

        from src.models.classical import ClassicalBundle

        bundle: ClassicalBundle = joblib.load(path)
    except Exception:  # noqa: BLE001
        return None

    def _predict(pos: np.ndarray, vel: np.ndarray, hist: np.ndarray) -> np.ndarray:
        # Build a fake window (L, F) expected by classical: pos, vel, ...
        L = 30
        F = 12
        x = np.zeros((1, L, F), dtype=np.float32)
        mask = np.ones((1, L), dtype=np.float32)
        h = np.asarray(hist, dtype=np.float32)
        if len(h) == 0:
            h = pos.reshape(1, 3)
        # Fill trailing history
        n = min(L, len(h))
        x[0, -n:, :3] = h[-n:]
        x[0, :, 3:6] = vel.reshape(1, 3)
        x[0, :, 8] = 1.0
        try:
            disp = bundle.predict_future(x, mask)[0]  # (H,3) displacements
        except Exception:  # noqa: BLE001
            return cv_predictor(horizon, dt)(pos, vel, hist)
        return pos.reshape(1, 3) + disp[:horizon]

    return _predict


def make_predictor(name: str, **kwargs: Any) -> PredictorFn:
    key = name.lower()
    if key in ("cv", "constant_velocity"):
        return cv_predictor(horizon=int(kwargs.get("horizon", 20)), dt=float(kwargs.get("dt", 0.1)))
    if key in ("ca", "constant_acceleration"):
        return ca_predictor(horizon=int(kwargs.get("horizon", 20)), dt=float(kwargs.get("dt", 0.1)))
    if key in ("weave", "weave_aware"):
        return weave_aware_predictor(
            horizon=int(kwargs.get("horizon", 20)),
            dt=float(kwargs.get("dt", 0.1)),
        )
    if key.startswith("classical_") or key in ("xgboost", "random_forest", "svm"):
        art = kwargs.get("artifacts_dir", "artifacts")
        model = key.replace("classical_", "")
        pred = try_load_classical_predictor(art, name=model, horizon=int(kwargs.get("horizon", 20)))
        if pred is None:
            return cv_predictor(horizon=int(kwargs.get("horizon", 20)), dt=float(kwargs.get("dt", 0.1)))
        return pred
    raise ValueError(f"Unknown predictor: {name}")
