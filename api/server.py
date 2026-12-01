"""Starlette + Uvicorn API serving real-model engagement episodes.

Run:
  E:\\Drone intercept\\.venv\\Scripts\\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.guidance.interceptor_sim import (  # noqa: E402
    GUIDANCE_OPTIONS,
    REGIME_OPTIONS,
    available_predictor_options,
    get_or_cache_episode,
    load_benchmark_bundle,
)

ART = ROOT / "artifacts"
CFG = ROOT / "configs" / "default.yaml"
CACHE = ART / "episodes"

PRED_LABELS = {
    "cv": "CV baseline",
    "ca": "CA baseline",
    "imm_ekf": "IMM-EKF",
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "svm": "RBF-SVM",
    "gru": "Residual GRU",
    "tcn": "Causal TCN",
    "transformer": "Micro-Transformer",
}

GUID_LABELS = {
    "pure_pursuit": "Pure Pursuit",
    "apn": "3D APN",
    "predictive_lead": "Predictive Lead-Point",
}


def _arr(a: np.ndarray) -> list:
    return np.asarray(a, dtype=np.float64).tolist()


def _episode_to_json(ep) -> dict[str, Any]:
    out: dict[str, Any] = {
        "t": _arr(ep.t),
        "target_true": _arr(ep.target_true),
        "target_vel": _arr(ep.target_vel),
        "radar_obs": _arr(ep.radar_obs),
        "radar_valid": np.asarray(ep.radar_valid, dtype=bool).tolist(),
        "interceptor": _arr(ep.interceptor),
        "interceptor_vel": _arr(ep.interceptor_vel),
        "interceptor_acc": _arr(
            ep.interceptor_acc
            if getattr(ep, "interceptor_acc", None) is not None
            and len(getattr(ep, "interceptor_acc", [])) > 0
            else np.zeros_like(ep.interceptor_vel)
        ),
        "predicted": _arr(ep.predicted),
        "predicted_std": None if ep.predicted_std is None else _arr(ep.predicted_std),
        "range_m": _arr(ep.range_m),
        "closing_mps": _arr(ep.closing_mps),
        "hit": bool(ep.hit),
        "miss_m": float(ep.miss_m),
        "closest_idx": int(ep.closest_idx),
        "kill_radius_m": float(ep.kill_radius_m),
        "protected_dome_m": float(ep.protected_dome_m),
        "launch_range_m": float(ep.launch_range_m),
        "time_to_intercept_s": ep.time_to_intercept_s,
        "reason": str(ep.reason),
        "inference_latency_ms": float(ep.inference_latency_ms),
        "n_frames": int(ep.n_frames),
        "has_uncertainty": bool(ep.has_uncertainty),
        "meta": dict(ep.meta or {}),
        "launch_origin": _arr(
            getattr(ep, "launch_origin", np.array([14.0, -8.0, 3.2]))
        ),
    }
    return out


async def options(_request: Request) -> JSONResponse:
    preds = available_predictor_options(ART)
    return JSONResponse(
        {
            "regimes": list(REGIME_OPTIONS),
            "predictors": [
                {"id": p, "label": PRED_LABELS.get(p, p)} for p in preds
            ],
            "guidance": [
                {"id": g, "label": GUID_LABELS.get(g, g)} for g in GUIDANCE_OPTIONS
            ],
            "radar": ["Clean", "Harsh"],
            "kill_radius_default": 3.5,
        }
    )


async def episode(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        body = {}
    if not isinstance(body, dict):
        body = {}

    regime = str(body.get("regime", "Cruise_Approach"))
    predictor = str(body.get("predictor", "cv"))
    guidance = str(body.get("guidance", "predictive_lead"))
    radar = str(body.get("radar", "Clean"))
    kill_radius_m = float(body.get("kill_radius_m", 3.5))
    seed = int(body.get("seed", 0))
    force = bool(body.get("force", False))

    avail = available_predictor_options(ART)
    if predictor not in avail:
        return JSONResponse(
            {"error": f"Predictor '{predictor}' not available", "available": avail},
            status_code=400,
        )

    try:
        ep = get_or_cache_episode(
            regime=regime,
            predictor=predictor,
            guidance=guidance,
            radar=radar,
            kill_radius_m=kill_radius_m,
            seed=seed,
            force=force,
            artifacts_dir=ART,
            config_path=CFG,
            cache_dir=CACHE,
        )
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=500)

    return JSONResponse(_episode_to_json(ep))


async def benchmarks(_request: Request) -> JSONResponse:
    return JSONResponse(load_benchmark_bundle(ART))


async def health(_request: Request) -> JSONResponse:
    return JSONResponse({"ok": True, "root": str(ROOT)})


routes = [
    Route("/api/health", health, methods=["GET"]),
    Route("/api/options", options, methods=["GET"]),
    Route("/api/episode", episode, methods=["POST"]),
    Route("/api/benchmarks", benchmarks, methods=["GET"]),
]

app = Starlette(routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.server:app", host="127.0.0.1", port=8000, reload=False)
