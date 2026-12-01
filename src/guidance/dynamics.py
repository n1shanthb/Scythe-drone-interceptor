"""3-DOF interceptor point-mass dynamics with speed / accel / lag limits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Mobile SAM TEL canister mouth (ENU meters) — matches Environment.tsx launcher.
DEFAULT_LAUNCH_ORIGIN_ENU = np.array([14.0, -8.0, 3.2], dtype=np.float64)


@dataclass
class InterceptorConfig:
    v_max_mps: float = 55.0
    a_max_g: float = 8.0
    actuator_tau_s: float = 0.12
    physics_dt: float = 0.05
    g0: float = 9.80665
    boost_duration_s: float = 0.45
    boost_accel_mps2: float = 95.0
    pitch_over_duration_s: float = 0.85
    launch_elev_deg: float = 62.0

    @property
    def a_max_mps2(self) -> float:
        return self.a_max_g * self.g0


@dataclass
class InterceptorState:
    position: np.ndarray  # (3,)
    velocity: np.ndarray  # (3,)
    accel: np.ndarray  # (3,) realized accel after lag
    flight_time_s: float = 0.0
    boost_dir: np.ndarray | None = None

    def copy(self) -> "InterceptorState":
        return InterceptorState(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            accel=self.accel.copy(),
            flight_time_s=float(self.flight_time_s),
            boost_dir=None if self.boost_dir is None else self.boost_dir.copy(),
        )


def clip_accel(a_cmd: np.ndarray, a_max: float) -> np.ndarray:
    a = np.asarray(a_cmd, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(a))
    if n > a_max and n > 1e-12:
        a = a * (a_max / n)
    return a


def _blend_boost_cmd(
    a_cmd: np.ndarray,
    state: InterceptorState,
    cfg: InterceptorConfig,
) -> np.ndarray:
    """Blend solid-rocket boost + pitch-over onto the guidance command."""
    t = float(state.flight_time_s)
    boost_t = float(cfg.boost_duration_s)
    pitch_t = float(cfg.pitch_over_duration_s)
    a_guide = np.asarray(a_cmd, dtype=np.float64).reshape(3)

    if state.boost_dir is None:
        return a_guide

    boost_dir = state.boost_dir
    if t < boost_t:
        # Hard vertical/angled boost — guidance barely affects the stack yet.
        a_boost = boost_dir * float(cfg.boost_accel_mps2)
        return 0.85 * a_boost + 0.15 * a_guide

    if t < boost_t + pitch_t:
        # Aggressive pitch-over: ramp from boost axis onto guidance lead.
        u = (t - boost_t) / max(pitch_t, 1e-6)
        a_boost = boost_dir * float(cfg.boost_accel_mps2) * (1.0 - 0.55 * u)
        return (1.0 - u) * a_boost + u * a_guide

    return a_guide


def step_interceptor(
    state: InterceptorState,
    a_cmd: np.ndarray,
    *,
    cfg: InterceptorConfig | None = None,
) -> InterceptorState:
    """Advance interceptor one physics step with first-order accel lag + speed cap."""
    cfg = cfg or InterceptorConfig()
    dt = cfg.physics_dt
    blended = _blend_boost_cmd(a_cmd, state, cfg)
    # Allow higher G during boost/pitch-over so the SAM arc is visible.
    a_cap = cfg.a_max_mps2
    if state.flight_time_s < cfg.boost_duration_s + cfg.pitch_over_duration_s:
        a_cap = max(a_cap, float(cfg.boost_accel_mps2) * 1.05)
    a_des = clip_accel(blended, a_cap)
    # First-order lag: da/dt = (a_des - a) / tau
    alpha = dt / max(cfg.actuator_tau_s, 1e-3)
    alpha = min(max(alpha, 0.0), 1.0)
    accel = state.accel + alpha * (a_des - state.accel)
    accel = clip_accel(accel, a_cap)

    velocity = state.velocity + accel * dt
    speed = float(np.linalg.norm(velocity))
    if speed > cfg.v_max_mps and speed > 1e-12:
        velocity = velocity * (cfg.v_max_mps / speed)

    position = state.position + velocity * dt
    return InterceptorState(
        position=position,
        velocity=velocity,
        accel=accel,
        flight_time_s=float(state.flight_time_s) + dt,
        boost_dir=None if state.boost_dir is None else state.boost_dir.copy(),
    )


def launch_state(
    target_pos: np.ndarray,
    *,
    launch_origin: np.ndarray | None = None,
    initial_speed: float = 18.0,
    cfg: InterceptorConfig | None = None,
) -> InterceptorState:
    """Angled SAM tube launch toward the inbound threat (boost then pitch-over)."""
    cfg = cfg or InterceptorConfig()
    origin = (
        DEFAULT_LAUNCH_ORIGIN_ENU.copy()
        if launch_origin is None
        else np.asarray(launch_origin, dtype=np.float64)
    )
    los = np.asarray(target_pos, dtype=np.float64) - origin
    horiz = np.array([los[0], los[1], 0.0], dtype=np.float64)
    hn = float(np.linalg.norm(horiz))
    if hn < 1e-6:
        horiz = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        hn = 1.0
    horiz = horiz / hn
    elev = np.deg2rad(float(cfg.launch_elev_deg))
    # Boost axis: mostly up, slightly toward the target azimuth.
    boost_dir = horiz * float(np.cos(elev)) + np.array([0.0, 0.0, float(np.sin(elev))])
    bn = float(np.linalg.norm(boost_dir))
    boost_dir = boost_dir / bn if bn > 1e-9 else np.array([0.0, 0.0, 1.0])
    v0 = boost_dir * min(initial_speed, cfg.v_max_mps)
    return InterceptorState(
        position=origin.copy(),
        velocity=v0,
        accel=np.zeros(3),
        flight_time_s=0.0,
        boost_dir=boost_dir,
    )
