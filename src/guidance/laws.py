"""Guidance laws: Pure Pursuit, 3D APN, ML Predictive Lead-Point."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np


class GuidanceLaw(Protocol):
    def __call__(
        self,
        interceptor_pos: np.ndarray,
        interceptor_vel: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        *,
        predicted_path: np.ndarray | None = None,
        dt: float = 0.05,
    ) -> np.ndarray: ...


@dataclass
class PurePursuit:
    """Steer acceleration toward current line-of-sight (pursuit)."""

    gain: float = 2.5
    v_cmd: float = 55.0

    def __call__(
        self,
        interceptor_pos: np.ndarray,
        interceptor_vel: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        *,
        predicted_path: np.ndarray | None = None,
        dt: float = 0.05,
    ) -> np.ndarray:
        los = np.asarray(target_pos, dtype=np.float64) - np.asarray(interceptor_pos, dtype=np.float64)
        r = float(np.linalg.norm(los))
        if r < 1e-6:
            return np.zeros(3)
        u = los / r
        v_des = u * self.v_cmd
        return self.gain * (v_des - np.asarray(interceptor_vel, dtype=np.float64))


@dataclass
class AugmentedPN3D:
    """3D Augmented Proportional Navigation with optional target-normal accel."""

    N: float = 4.0
    use_target_accel: bool = True

    def __call__(
        self,
        interceptor_pos: np.ndarray,
        interceptor_vel: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        *,
        predicted_path: np.ndarray | None = None,
        dt: float = 0.05,
    ) -> np.ndarray:
        r_vec = np.asarray(target_pos, dtype=np.float64) - np.asarray(interceptor_pos, dtype=np.float64)
        v_rel = np.asarray(target_vel, dtype=np.float64) - np.asarray(interceptor_vel, dtype=np.float64)
        r = float(np.linalg.norm(r_vec))
        if r < 1e-3:
            return np.zeros(3)
        u_los = r_vec / r
        # Closing velocity (positive when closing)
        vc = float(-np.dot(v_rel, u_los))
        # LOS rotation: Omega = (r x v_rel) / r^2
        omega = np.cross(r_vec, v_rel) / (r * r)
        # PN term: N * Vc * (Omega x u_los)
        a_pn = self.N * max(vc, 0.0) * np.cross(omega, u_los)

        a_aug = np.zeros(3)
        if self.use_target_accel and predicted_path is not None and len(predicted_path) >= 3:
            # Finite-difference target accel from predicted absolute path
            p = np.asarray(predicted_path, dtype=np.float64)
            # path may be displacements or absolute; treat as absolute if near target
            if np.linalg.norm(p[0] - target_pos) > 50.0:
                # interpret as future displacements from current target
                p = target_pos.reshape(1, 3) + p
            v0 = (p[1] - p[0]) / max(dt, 1e-3)
            v1 = (p[2] - p[1]) / max(dt, 1e-3)
            a_t = (v1 - v0) / max(dt, 1e-3)
            a_n = float(np.linalg.norm(a_t))
            if a_n > 30.0:
                a_t = a_t * (30.0 / a_n)
            # Keep only component normal to LOS
            a_aug = (self.N / 2.0) * (a_t - np.dot(a_t, u_los) * u_los)
        elif self.use_target_accel:
            # Fallback: differentiate velocity if we only have instantaneous vel
            # (zero augmentation without history)
            a_aug = np.zeros(3)

        return a_pn + a_aug


@dataclass
class PredictiveLeadPoint:
    """Steer toward horizon-optimal intercept point from predicted path."""

    gain: float = 3.0
    v_int: float = 55.0
    max_tgo_s: float = 20.0

    def __call__(
        self,
        interceptor_pos: np.ndarray,
        interceptor_vel: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        *,
        predicted_path: np.ndarray | None = None,
        dt: float = 0.05,
    ) -> np.ndarray:
        p_i = np.asarray(interceptor_pos, dtype=np.float64)
        if predicted_path is None or len(predicted_path) == 0:
            # Fall back to pursuit of current target
            aim = np.asarray(target_pos, dtype=np.float64)
        else:
            path = np.asarray(predicted_path, dtype=np.float64)
            # Convert displacements -> absolute if needed
            if np.linalg.norm(path[0] - target_pos) > 50.0:
                path = target_pos.reshape(1, 3) + path
            aim = _best_lead_point(p_i, path, v_int=self.v_int, dt=dt, max_tgo=self.max_tgo_s)

        los = aim - p_i
        r = float(np.linalg.norm(los))
        if r < 1e-6:
            return np.zeros(3)
        u = los / r
        v_des = u * self.v_int
        return self.gain * (v_des - np.asarray(interceptor_vel, dtype=np.float64))


def _best_lead_point(
    interceptor_pos: np.ndarray,
    predicted_abs_path: np.ndarray,
    *,
    v_int: float,
    dt: float,
    max_tgo: float,
) -> np.ndarray:
    """Pick predicted waypoint whose range ≈ V_int * t_go."""
    best = predicted_abs_path[-1]
    best_score = float("inf")
    n = len(predicted_abs_path)
    for k in range(n):
        tgo = (k + 1) * dt
        if tgo > max_tgo:
            break
        aim = predicted_abs_path[k]
        reach = v_int * tgo
        dist = float(np.linalg.norm(aim - interceptor_pos))
        score = abs(dist - reach) + 0.05 * dist
        if score < best_score:
            best_score = score
            best = aim
    return best


def make_guidance(name: str, **kwargs) -> GuidanceLaw:
    key = name.lower().replace("-", "_").replace(" ", "_")
    if key in ("pp", "pure_pursuit", "pursuit"):
        return PurePursuit(**{k: v for k, v in kwargs.items() if k in PurePursuit.__dataclass_fields__})
    if key in ("apn", "pn", "augmented_pn", "augmented_pn3d"):
        return AugmentedPN3D(**{k: v for k, v in kwargs.items() if k in AugmentedPN3D.__dataclass_fields__})
    if key in ("lead", "predictive", "predictive_lead", "ml_lead", "lead_point"):
        return PredictiveLeadPoint(
            **{k: v for k, v in kwargs.items() if k in PredictiveLeadPoint.__dataclass_fields__}
        )
    raise ValueError(f"Unknown guidance law: {name}")


PredictorFn = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
# (target_pos, target_vel, history_abs) -> predicted absolute future path (H, 3)


def cv_predictor(horizon: int = 20, dt: float = 0.1) -> PredictorFn:
    """Constant-velocity absolute future path from current state."""

    def _predict(pos: np.ndarray, vel: np.ndarray, _hist: np.ndarray) -> np.ndarray:
        steps = np.arange(1, horizon + 1, dtype=np.float64)[:, None]
        return pos.reshape(1, 3) + steps * dt * vel.reshape(1, 3)

    return _predict
