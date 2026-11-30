"""Classical ML: kinematic features + residual multi-horizon forecasting.

Trees cannot extrapolate absolute coordinates — all features/targets stay in
the window's target-body frame, and regression predicts residuals over a
constant-velocity baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR

try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGB = True
except Exception:  # noqa: BLE001
    HAS_XGB = False


ModelName = Literal["xgboost", "random_forest", "svm"]


def _slice_lookback(x: np.ndarray, n_frames: int) -> np.ndarray:
    """Take the last n_frames of a (L, F) window (causal)."""
    if n_frames >= len(x):
        return x
    return x[-n_frames:]


def extract_kinematic_features(
    x_hist: np.ndarray,
    mask_hist: np.ndarray,
    *,
    lookbacks_s: list[float] | None = None,
    dt: float = 0.1,
) -> np.ndarray:
    """Engineer a fixed feature vector from one body-frame history window.

    x_hist: (L, F) with FEATURE_NAMES layout from window_dataset.
    """
    lookbacks_s = lookbacks_s or [0.5, 1.5, 3.0]
    x = np.asarray(x_hist, dtype=np.float64)
    m = np.asarray(mask_hist, dtype=np.float64)
    feats: list[float] = []

    # Latest state
    feats.extend(x[-1, :6].tolist())  # local pos + vel
    feats.append(float(x[-1, 6]))  # r_norm
    feats.append(float(x[-1, 7]))  # vr
    feats.append(float(m[-1]))
    feats.append(float(x[-1, 9]))  # dt_gap
    feats.append(float(x[-1, 10]))  # sin_el
    feats.append(float(x[-1, 11]))  # cos_el

    speed = np.linalg.norm(x[:, 3:6], axis=1)
    feats.append(float(speed[-1]))

    for lb in lookbacks_s:
        n = max(2, int(round(lb / dt)))
        seg = _slice_lookback(x, n)
        mseg = _slice_lookback(m, n)
        pos = seg[:, :3]
        vel = seg[:, 3:6]
        dpos = pos[-1] - pos[0]
        feats.extend(dpos.tolist())
        feats.extend(np.mean(vel, axis=0).tolist())
        feats.extend(np.std(vel, axis=0).tolist())
        # Accel / jerk proxies
        if len(vel) >= 3:
            acc = np.diff(vel, axis=0) / dt
            feats.extend(np.mean(acc, axis=0).tolist())
            feats.append(float(np.mean(np.linalg.norm(acc, axis=1))))
            if len(acc) >= 2:
                jerk = np.diff(acc, axis=0) / dt
                feats.append(float(np.mean(np.linalg.norm(jerk, axis=1))))
            else:
                feats.append(0.0)
        else:
            feats.extend([0.0, 0.0, 0.0, 0.0, 0.0])
        # Horizontal curvature proxy
        vxy = vel[:, :2]
        sp = np.linalg.norm(vxy, axis=1) + 1e-6
        if len(vxy) >= 2:
            cross = vxy[:-1, 0] * vxy[1:, 1] - vxy[:-1, 1] * vxy[1:, 0]
            feats.append(float(np.mean(np.abs(cross) / (sp[:-1] * sp[1:]))))
        else:
            feats.append(0.0)
        # Heading rate
        headings = np.arctan2(vel[:, 0], vel[:, 1])
        if len(headings) >= 2:
            dpsi = np.diff(np.unwrap(headings)) / dt
            feats.append(float(np.mean(np.abs(dpsi))))
        else:
            feats.append(0.0)
        feats.append(float(np.mean(mseg)))
        feats.append(float(np.mean(seg[:, 9])))  # mean staleness

    return np.asarray(feats, dtype=np.float64)


def batch_extract_features(
    X: np.ndarray,
    mask: np.ndarray,
    *,
    lookbacks_s: list[float] | None = None,
    dt: float = 0.1,
) -> np.ndarray:
    """X: (N, L, F), mask: (N, L) -> (N, D)."""
    return np.stack(
        [
            extract_kinematic_features(X[i], mask[i], lookbacks_s=lookbacks_s, dt=dt)
            for i in range(len(X))
        ],
        axis=0,
    )


def cv_baseline_displacements(
    x_hist: np.ndarray,
    horizon: int,
    dt: float = 0.1,
) -> np.ndarray:
    """Constant-velocity future displacements from last body-frame velocity."""
    vel = np.asarray(x_hist[-1, 3:6], dtype=np.float64)
    ks = np.arange(1, horizon + 1, dtype=np.float64)[:, None]
    return ks * dt * vel[None, :]


def residual_targets(y_future: np.ndarray, x_hist: np.ndarray, dt: float = 0.1) -> np.ndarray:
    """y_future (H,3) minus CV baseline -> residual (H,3)."""
    base = cv_baseline_displacements(x_hist, y_future.shape[0], dt=dt)
    return np.asarray(y_future, dtype=np.float64) - base


def batch_residual_targets(Y: np.ndarray, X: np.ndarray, dt: float = 0.1) -> np.ndarray:
    """Y: (N,H,3), X: (N,L,F) -> (N, H*3) flattened residuals."""
    res = np.stack(
        [residual_targets(Y[i], X[i], dt=dt).reshape(-1) for i in range(len(Y))],
        axis=0,
    )
    return res


@dataclass
class ClassicalBundle:
    """Trained classifier + residual forecaster for one algorithm family."""

    name: ModelName
    classifier: Any
    regressor: Any
    lookbacks_s: list[float] = field(default_factory=lambda: [0.5, 1.5, 3.0])
    dt: float = 0.1
    horizon: int = 20
    feature_dim: int = 0
    label_encoder: Any = None

    def predict_regime(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        feats = batch_extract_features(X, mask, lookbacks_s=self.lookbacks_s, dt=self.dt)
        pred = self.classifier.predict(feats)
        if self.label_encoder is not None:
            pred = self.label_encoder.inverse_transform(pred)
        return pred

    def predict_future(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        feats = batch_extract_features(X, mask, lookbacks_s=self.lookbacks_s, dt=self.dt)
        resid = self.regressor.predict(feats).reshape(len(X), self.horizon, 3)
        out = np.zeros_like(resid)
        for i in range(len(X)):
            out[i] = resid[i] + cv_baseline_displacements(X[i], self.horizon, dt=self.dt)
        return out

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> ClassicalBundle:
        return joblib.load(path)


def _make_classifier(name: ModelName, cfg: dict) -> Any:
    if name == "xgboost":
        if not HAS_XGB:
            raise ImportError("xgboost is not installed; pip install xgboost")
        p = cfg.get("xgboost", {})
        return XGBClassifier(
            n_estimators=int(p.get("n_estimators", 300)),
            max_depth=int(p.get("max_depth", 6)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            subsample=float(p.get("subsample", 0.9)),
            colsample_bytree=float(p.get("colsample_bytree", 0.9)),
            objective="multi:softprob",
            # Let XGBoost infer classes from y (handles missing regime ids)
            n_jobs=4,
            tree_method="hist",
            verbosity=0,
        )
    if name == "random_forest":
        p = cfg.get("random_forest", {})
        return RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 200)),
            max_depth=int(p.get("max_depth", 12)),
            min_samples_leaf=int(p.get("min_samples_leaf", 4)),
            n_jobs=4,
            random_state=42,
        )
    # svm
    p = cfg.get("svm", {})
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                SVC(
                    kernel=p.get("kernel", "rbf"),
                    C=float(p.get("C", 2.0)),
                    gamma=p.get("gamma", "scale"),
                ),
            ),
        ]
    )


def _make_regressor(name: ModelName, cfg: dict) -> Any:
    if name == "xgboost":
        if not HAS_XGB:
            raise ImportError("xgboost is not installed; pip install xgboost")
        p = cfg.get("xgboost", {})
        base = XGBRegressor(
            n_estimators=int(p.get("n_estimators", 300)),
            max_depth=int(p.get("max_depth", 6)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            subsample=float(p.get("subsample", 0.9)),
            colsample_bytree=float(p.get("colsample_bytree", 0.9)),
            n_jobs=4,
            tree_method="hist",
            verbosity=0,
        )
        return MultiOutputRegressor(base, n_jobs=2)
    if name == "random_forest":
        p = cfg.get("random_forest", {})
        return RandomForestRegressor(
            n_estimators=int(p.get("n_estimators", 200)),
            max_depth=int(p.get("max_depth", 12)),
            min_samples_leaf=int(p.get("min_samples_leaf", 4)),
            n_jobs=4,
            random_state=42,
        )
    p = cfg.get("svm", {})
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "reg",
                MultiOutputRegressor(
                    SVR(
                        kernel=p.get("kernel", "rbf"),
                        C=float(p.get("C", 2.0)),
                        gamma=p.get("gamma", "scale"),
                    ),
                    n_jobs=2,
                ),
            ),
        ]
    )


def train_classical(
    name: ModelName,
    X_train: np.ndarray,
    mask_train: np.ndarray,
    y_train: np.ndarray,
    regime_train: np.ndarray,
    *,
    cfg: dict | None = None,
    dt: float = 0.1,
    max_train_samples: int | None = 20000,
    seed: int = 42,
) -> ClassicalBundle:
    """Train classifier + residual forecaster on window arrays."""
    cfg = cfg or {}
    lookbacks = list(cfg.get("feature_lookbacks_s", [0.5, 1.5, 3.0]))
    horizon = int(y_train.shape[1])

    n = len(X_train)
    rng = np.random.default_rng(seed)
    if max_train_samples is not None and n > max_train_samples:
        idx = rng.choice(n, size=max_train_samples, replace=False)
        X_train = X_train[idx]
        mask_train = mask_train[idx]
        y_train = y_train[idx]
        regime_train = regime_train[idx]

    feats = batch_extract_features(X_train, mask_train, lookbacks_s=lookbacks, dt=dt)
    resid = batch_residual_targets(y_train, X_train, dt=dt)

    clf = _make_classifier(name, cfg)
    reg = _make_regressor(name, cfg)
    # Encode regimes to contiguous 0..K-1 (required by XGBoost)
    label_encoder = LabelEncoder()
    y_cls = label_encoder.fit_transform(regime_train)
    clf.fit(feats, y_cls)

    # RBF SVR multi-output is O(n^2) per target — subsample residual fit only
    if name == "svm" and len(feats) > 4000:
        r_idx = rng.choice(len(feats), size=4000, replace=False)
        reg.fit(feats[r_idx], resid[r_idx])
    else:
        reg.fit(feats, resid)

    return ClassicalBundle(
        name=name,
        classifier=clf,
        regressor=reg,
        lookbacks_s=lookbacks,
        dt=dt,
        horizon=horizon,
        feature_dim=feats.shape[1],
        label_encoder=label_encoder,
    )
