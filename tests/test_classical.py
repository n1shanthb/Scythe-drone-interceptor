"""Classical ML residual forecasting / feature tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.window_dataset import FEATURE_NAMES
from src.models.classical import (
    HAS_XGB,
    batch_extract_features,
    cv_baseline_displacements,
    extract_kinematic_features,
    residual_targets,
    train_classical,
)


def _fake_batch(n: int = 64, L: int = 30, H: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    F = len(FEATURE_NAMES)
    X = rng.normal(size=(n, L, F))
    # Make velocity consistent-ish
    for i in range(n):
        vel = rng.normal(size=3) * 5
        for t in range(L):
            X[i, t, :3] = vel * (t - L) * 0.1
            X[i, t, 3:6] = vel
            X[i, t, 6] = 0.5
            X[i, t, 8] = 1.0
            X[i, t, 9] = 0.0
    mask = np.ones((n, L), dtype=np.float64)
    # Future = CV continuation + small residual
    Y = np.zeros((n, H, 3))
    for i in range(n):
        base = cv_baseline_displacements(X[i], H, dt=0.1)
        Y[i] = base + rng.normal(0, 0.2, size=(H, 3))
    regime = rng.integers(0, 5, size=n)
    return X, mask, Y, regime


def test_feature_vector_is_finite_and_fixed_dim():
    X, mask, _, _ = _fake_batch(8)
    f0 = extract_kinematic_features(X[0], mask[0])
    feats = batch_extract_features(X, mask)
    assert feats.shape == (8, len(f0))
    assert np.all(np.isfinite(feats))


def test_residual_targets_near_zero_for_pure_cv():
    x = np.zeros((30, len(FEATURE_NAMES)))
    vel = np.array([10.0, -2.0, 1.0])
    for t in range(30):
        x[t, 3:6] = vel
    H = 20
    y = cv_baseline_displacements(x, H, dt=0.1)
    resid = residual_targets(y, x, dt=0.1)
    assert np.allclose(resid, 0.0, atol=1e-9)


def test_train_random_forest_smoke():
    X, mask, Y, regime = _fake_batch(80)
    bundle = train_classical(
        "random_forest",
        X,
        mask,
        Y,
        regime,
        cfg={
            "feature_lookbacks_s": [0.5, 1.5],
            "random_forest": {"n_estimators": 20, "max_depth": 6, "min_samples_leaf": 2},
        },
        max_train_samples=80,
    )
    pred = bundle.predict_future(X[:10], mask[:10])
    regimes = bundle.predict_regime(X[:10], mask[:10])
    assert pred.shape == (10, 20, 3)
    assert regimes.shape == (10,)
    assert np.all(np.isfinite(pred))


@pytest.mark.skipif(not HAS_XGB, reason="xgboost not installed")
def test_train_xgboost_smoke():
    X, mask, Y, regime = _fake_batch(60)
    bundle = train_classical(
        "xgboost",
        X,
        mask,
        Y,
        regime,
        cfg={
            "feature_lookbacks_s": [0.5, 1.5],
            "xgboost": {"n_estimators": 15, "max_depth": 3, "learning_rate": 0.1},
        },
        max_train_samples=60,
    )
    pred = bundle.predict_future(X[:5], mask[:5])
    assert pred.shape == (5, 20, 3)
