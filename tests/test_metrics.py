"""Metric helper tests."""

from __future__ import annotations

import numpy as np

from src.guidance.metrics import ade, fde, hit_rate, miss_distance, summarize_forecast


def test_ade_fde_zero_on_identity():
    y = np.zeros((4, 20, 3))
    y[..., 0] = np.arange(20)[None, :]
    assert ade(y, y) == 0.0
    assert fde(y, y) == 0.0


def test_miss_and_hit_rate():
    a = np.zeros((10, 3))
    b = np.zeros((10, 3))
    b[:, 0] = 2.0
    assert abs(miss_distance(a, b) - 2.0) < 1e-9
    assert abs(hit_rate(np.array([1.0, 2.0, 5.0]), 3.0) - (2.0 / 3.0)) < 1e-9


def test_summarize_forecast_keys():
    pred = np.random.randn(5, 20, 3)
    truth = pred + 0.1
    s = summarize_forecast(pred, truth, latency_ms=1.5)
    assert "ade_m" in s and "fde_m" in s and s["latency_ms"] == 1.5
