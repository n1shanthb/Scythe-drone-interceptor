"""Forecasting and engagement evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np


def ade(pred: np.ndarray, truth: np.ndarray) -> float:
    """Average Displacement Error over the horizon (meters).

    pred, truth: (..., H, 3)
    """
    err = np.linalg.norm(np.asarray(pred) - np.asarray(truth), axis=-1)
    return float(np.mean(err))


def fde(pred: np.ndarray, truth: np.ndarray) -> float:
    """Final Displacement Error at last horizon step (meters)."""
    p = np.asarray(pred)
    t = np.asarray(truth)
    err = np.linalg.norm(p[..., -1, :] - t[..., -1, :], axis=-1)
    return float(np.mean(err))


def miss_distance(interceptor_path: np.ndarray, target_path: np.ndarray) -> float:
    """Minimum Euclidean distance between interceptor and target paths."""
    a = np.asarray(interceptor_path, dtype=np.float64)
    b = np.asarray(target_path, dtype=np.float64)
    n = min(len(a), len(b))
    if n == 0:
        return float("inf")
    return float(np.min(np.linalg.norm(a[:n] - b[:n], axis=1)))


def hit_rate(miss_distances: np.ndarray, kill_radius_m: float) -> float:
    """Fraction of engagements with miss <= kill radius."""
    md = np.asarray(miss_distances, dtype=np.float64)
    if len(md) == 0:
        return 0.0
    return float(np.mean(md <= kill_radius_m))


def classification_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def summarize_forecast(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    regimes_true: np.ndarray | None = None,
    regimes_pred: np.ndarray | None = None,
    latency_ms: float | None = None,
) -> dict[str, Any]:
    """Bundle common Milestone-2 evaluation numbers."""
    out: dict[str, Any] = {
        "ade_m": ade(pred, truth),
        "fde_m": fde(pred, truth),
        "n": int(np.asarray(pred).shape[0]),
    }
    if regimes_true is not None and regimes_pred is not None:
        out["regime_acc"] = classification_accuracy(regimes_true, regimes_pred)
    if latency_ms is not None:
        out["latency_ms"] = float(latency_ms)
    return out
