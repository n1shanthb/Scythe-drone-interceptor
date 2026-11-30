"""3-DOF interceptor point-mass dynamics with speed / accel / lag limits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class InterceptorConfig:
    v_max_mps: float = 55.0
    a_max_g: float = 6.0
    actuator_tau_s: float = 0.12
    physics_dt: float = 0.05
    g0: float = 9.80665

    @property
    def a_max_mps2(self) -> float:
        return self.a_max_g * self.g0


@dataclass
class InterceptorState:
    position: np.ndarray  # (3,)
    velocity: np.ndarray  # (3,)
    accel: np.ndarray  # (3,) realized accel after lag

    def copy(self) -> "InterceptorState":
        return InterceptorState(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            accel=self.accel.copy(),
        )


def clip_accel(a_cmd: np.ndarray, a_max: float) -> np.ndarray:
    a = np.asarray(a_cmd, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(a))
    if n > a_max and n > 1e-12:
        a = a * (a_max / n)
    return a


def step_interceptor(
    state: InterceptorState,
    a_cmd: np.ndarray,
    *,
    cfg: InterceptorConfig | None = None,
) -> InterceptorState:
    """Advance interceptor one physics step with first-order accel lag + speed cap."""
    cfg = cfg or InterceptorConfig()
    dt = cfg.physics_dt
    a_des = clip_accel(a_cmd, cfg.a_max_mps2)
    # First-order lag: da/dt = (a_des - a) / tau
    alpha = dt / max(cfg.actuator_tau_s, 1e-3)
    alpha = min(max(alpha, 0.0), 1.0)
    accel = state.accel + alpha * (a_des - state.accel)
    accel = clip_accel(accel, cfg.a_max_mps2)

    velocity = state.velocity + accel * dt
    speed = float(np.linalg.norm(velocity))
    if speed > cfg.v_max_mps and speed > 1e-12:
        velocity = velocity * (cfg.v_max_mps / speed)

    position = state.position + velocity * dt
    return InterceptorState(position=position, velocity=velocity, accel=accel)


def launch_state(
    target_pos: np.ndarray,
    *,
    launch_origin: np.ndarray | None = None,
    initial_speed: float = 20.0,
    cfg: InterceptorConfig | None = None,
) -> InterceptorState:
    """Point interceptor toward target from defended asset with modest initial speed."""
    cfg = cfg or InterceptorConfig()
    origin = np.zeros(3, dtype=np.float64) if launch_origin is None else np.asarray(launch_origin, dtype=np.float64)
    los = np.asarray(target_pos, dtype=np.float64) - origin
    n = float(np.linalg.norm(los))
    direction = los / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
    v0 = direction * min(initial_speed, cfg.v_max_mps)
    return InterceptorState(position=origin.copy(), velocity=v0, accel=np.zeros(3))
