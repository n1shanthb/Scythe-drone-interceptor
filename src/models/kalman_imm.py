"""Interacting Multiple Model EKF baseline (CV / CA / Coordinated-Turn).

Tracks a 3D aerial target from noisy ENU radar measurements. On dropouts
(mask=False) the filter coasts with predict-only covariance growth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class IMMConfig:
    process_noise_q: float = 1.5
    meas_noise_scale: float = 1.0
    gate_chi2: float = 9.21  # ~95% for 3 DoF
    sigma_pos_m: float = 2.5
    dt: float = 0.1


class _BaseEKF:
    """Minimal linear KF used by IMM modes (CV / CA / CT linearized)."""

    name: str = "base"

    def __init__(self, dim_x: int, cfg: IMMConfig):
        self.cfg = cfg
        self.dim_x = dim_x
        self.x = np.zeros(dim_x, dtype=np.float64)
        self.P = np.eye(dim_x, dtype=np.float64) * 25.0
        self.likelihood = 1.0

    def F_matrix(self, dt: float) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def Q_matrix(self, dt: float) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def H_matrix(self) -> np.ndarray:
        H = np.zeros((3, self.dim_x), dtype=np.float64)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        return H

    def R_matrix(self) -> np.ndarray:
        s = self.cfg.sigma_pos_m * self.cfg.meas_noise_scale
        return np.eye(3, dtype=np.float64) * (s**2)

    def predict(self, dt: float) -> None:
        F = self.F_matrix(dt)
        Q = self.Q_matrix(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z: np.ndarray) -> None:
        H = self.H_matrix()
        R = self.R_matrix()
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        try:
            Sinv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            Sinv = np.linalg.pinv(S)
        innov = float(y.T @ Sinv @ y)
        self.likelihood = float(
            np.exp(-0.5 * innov) / np.sqrt(max((2.0 * np.pi) ** 3 * np.linalg.det(S), 1e-30))
        )
        if innov > self.cfg.gate_chi2:
            # Soft-reject glint: inflate R and still lightly update
            R = R * 25.0
            S = H @ self.P @ H.T + R
            Sinv = np.linalg.inv(S)
        K = self.P @ H.T @ Sinv
        self.x = self.x + K @ y
        I = np.eye(self.dim_x)
        self.P = (I - K @ H) @ self.P

    def position(self) -> np.ndarray:
        return self.x[:3].copy()

    def velocity(self) -> np.ndarray:
        return self.x[3:6].copy()


class CVEKF(_BaseEKF):
    name = "cv"

    def __init__(self, cfg: IMMConfig):
        super().__init__(6, cfg)

    def F_matrix(self, dt: float) -> np.ndarray:
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        return F

    def Q_matrix(self, dt: float) -> np.ndarray:
        q = self.cfg.process_noise_q
        # Continuous white-noise accel discrete Q (piecewise)
        dt2, dt3 = dt * dt, dt**3
        qv = q * np.array(
            [
                [dt3 / 3, 0, 0, dt2 / 2, 0, 0],
                [0, dt3 / 3, 0, 0, dt2 / 2, 0],
                [0, 0, dt3 / 3, 0, 0, dt2 / 2],
                [dt2 / 2, 0, 0, dt, 0, 0],
                [0, dt2 / 2, 0, 0, dt, 0],
                [0, 0, dt2 / 2, 0, 0, dt],
            ],
            dtype=np.float64,
        )
        return qv


class CAEKF(_BaseEKF):
    name = "ca"

    def __init__(self, cfg: IMMConfig):
        super().__init__(9, cfg)

    def F_matrix(self, dt: float) -> np.ndarray:
        F = np.eye(9)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        F[0, 6] = F[1, 7] = F[2, 8] = 0.5 * dt * dt
        F[3, 6] = F[4, 7] = F[5, 8] = dt
        return F

    def Q_matrix(self, dt: float) -> np.ndarray:
        q = self.cfg.process_noise_q * 2.0
        G = np.zeros((9, 3))
        G[6, 0] = G[7, 1] = G[8, 2] = 1.0
        # jerk as discrete process on accel
        Qa = np.eye(3) * q * dt
        return G @ Qa @ G.T + np.eye(9) * 1e-6


class CTEKF(_BaseEKF):
    """Horizontal coordinated-turn + vertical CV (nearly-constant turn rate)."""

    name = "ct"

    def __init__(self, cfg: IMMConfig):
        # [x,y,z,vx,vy,vz,omega]
        super().__init__(7, cfg)

    def F_matrix(self, dt: float) -> np.ndarray:
        x = self.x
        omega = float(x[6])
        F = np.eye(7)
        if abs(omega) < 1e-4:
            F[0, 3] = dt
            F[1, 4] = dt
            F[2, 5] = dt
            return F
        s = np.sin(omega * dt)
        c = np.cos(omega * dt)
        F[0, 3] = s / omega
        F[0, 4] = (c - 1.0) / omega
        F[1, 3] = (1.0 - c) / omega
        F[1, 4] = s / omega
        F[2, 5] = dt
        F[3, 3] = c
        F[3, 4] = -s
        F[4, 3] = s
        F[4, 4] = c
        return F

    def Q_matrix(self, dt: float) -> np.ndarray:
        q = self.cfg.process_noise_q
        Q = np.eye(7) * 1e-4
        Q[3, 3] = Q[4, 4] = Q[5, 5] = q * dt
        Q[6, 6] = 0.05 * dt  # turn-rate process noise
        Q[0, 0] = Q[1, 1] = Q[2, 2] = q * dt**3 / 3.0
        return Q

    def predict(self, dt: float) -> None:
        # Nonlinear CT predict of mean, then linear F for cov
        omega = float(self.x[6])
        vx, vy, vz = self.x[3], self.x[4], self.x[5]
        if abs(omega) < 1e-4:
            self.x[0] += vx * dt
            self.x[1] += vy * dt
            self.x[2] += vz * dt
        else:
            s = np.sin(omega * dt)
            c = np.cos(omega * dt)
            self.x[0] += (s * vx + (c - 1.0) * vy) / omega
            self.x[1] += ((1.0 - c) * vx + s * vy) / omega
            self.x[2] += vz * dt
            self.x[3] = c * vx - s * vy
            self.x[4] = s * vx + c * vy
        F = self.F_matrix(dt)
        self.P = F @ self.P @ F.T + self.Q_matrix(dt)


class IMMFilter:
    """3-mode IMM mixing CV, CA, and CT filters."""

    def __init__(self, cfg: IMMConfig | None = None):
        self.cfg = cfg or IMMConfig()
        self.filters: list[_BaseEKF] = [CVEKF(self.cfg), CAEKF(self.cfg), CTEKF(self.cfg)]
        self.mu = np.ones(3) / 3.0
        # Markov mode transition
        p_stay = 0.90
        p_switch = (1.0 - p_stay) / 2.0
        self.Pi = np.full((3, 3), p_switch)
        np.fill_diagonal(self.Pi, p_stay)
        self._initialized = False

    def initialize(self, position: np.ndarray, velocity: np.ndarray | None = None) -> None:
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        vel = (
            np.asarray(velocity, dtype=np.float64).reshape(3)
            if velocity is not None
            else np.zeros(3)
        )
        for f in self.filters:
            f.x[:] = 0.0
            f.x[:3] = pos
            f.x[3:6] = vel
            f.P = np.eye(f.dim_x) * 25.0
            if isinstance(f, CTEKF):
                f.x[6] = 0.0
        self.mu[:] = 1.0 / 3.0
        self._initialized = True

    def _mix(self) -> None:
        c_j = self.Pi.T @ self.mu
        c_j = np.maximum(c_j, 1e-12)
        mu_ij = (self.Pi * self.mu[:, None]) / c_j[None, :]

        # Mix means into common 6D (pos+vel); accel/omega stay with their filters
        mixed_x = []
        mixed_P = []
        for j, fj in enumerate(self.filters):
            x0 = np.zeros(fj.dim_x)
            for i, fi in enumerate(self.filters):
                xi = np.zeros(fj.dim_x)
                xi[:6] = fi.x[:6]
                if fj.dim_x > 6:
                    # keep own higher-order states, lightly blend if same type
                    if fi.dim_x == fj.dim_x:
                        xi[6:] = fi.x[6:]
                x0 += mu_ij[i, j] * xi
            P0 = np.zeros((fj.dim_x, fj.dim_x))
            for i, fi in enumerate(self.filters):
                xi = np.zeros(fj.dim_x)
                xi[:6] = fi.x[:6]
                if fj.dim_x > 6 and fi.dim_x == fj.dim_x:
                    xi[6:] = fi.x[6:]
                dx = (xi - x0).reshape(-1, 1)
                Pi = np.eye(fj.dim_x) * 1.0
                Pi[: min(fi.dim_x, fj.dim_x), : min(fi.dim_x, fj.dim_x)] = fi.P[
                    : min(fi.dim_x, fj.dim_x), : min(fi.dim_x, fj.dim_x)
                ]
                P0 += mu_ij[i, j] * (Pi + dx @ dx.T)
            mixed_x.append(x0)
            mixed_P.append(P0)

        for j, fj in enumerate(self.filters):
            fj.x = mixed_x[j]
            fj.P = mixed_P[j]
        self._c_j = c_j

    def predict(self, dt: float | None = None) -> None:
        dt = self.cfg.dt if dt is None else dt
        if not self._initialized:
            return
        self._mix()
        for f in self.filters:
            f.predict(dt)

    def update(self, z: np.ndarray | None) -> None:
        """Update with ENU position measurement, or coast if z is None."""
        if not self._initialized:
            if z is not None:
                self.initialize(z)
            return
        if z is None or not np.all(np.isfinite(z)):
            # coast: likelihoods stay flat
            for f in self.filters:
                f.likelihood = 1.0
        else:
            z = np.asarray(z, dtype=np.float64).reshape(3)
            for f in self.filters:
                f.update(z)

        like = np.array([max(f.likelihood, 1e-300) for f in self.filters])
        c_j = getattr(self, "_c_j", np.ones(3) / 3.0)
        mu = c_j * like
        s = mu.sum()
        self.mu = mu / s if s > 0 else np.ones(3) / 3.0

    def step(self, z: np.ndarray | None, dt: float | None = None) -> np.ndarray:
        self.predict(dt)
        self.update(z)
        return self.combined_state()

    def combined_state(self) -> np.ndarray:
        """Return combined [x,y,z,vx,vy,vz]."""
        x = np.zeros(6)
        for w, f in zip(self.mu, self.filters):
            x += w * f.x[:6]
        return x

    def combined_position(self) -> np.ndarray:
        return self.combined_state()[:3]

    def combined_velocity(self) -> np.ndarray:
        return self.combined_state()[3:6]

    def forecast(self, horizon: int, dt: float | None = None) -> np.ndarray:
        """Open-loop CV forecast from combined state: (H, 3) future positions."""
        dt = self.cfg.dt if dt is None else dt
        pos = self.combined_position()
        vel = self.combined_velocity()
        out = np.zeros((horizon, 3), dtype=np.float64)
        for k in range(1, horizon + 1):
            out[k - 1] = pos + vel * (k * dt)
        return out

    def forecast_displacements(self, horizon: int, dt: float | None = None) -> np.ndarray:
        """Future positions relative to current combined position (H, 3)."""
        fut = self.forecast(horizon, dt=dt)
        return fut - self.combined_position()[None, :]


def run_imm_on_sequence(
    positions_meas: np.ndarray,
    mask: np.ndarray,
    *,
    horizon: int = 20,
    dt: float = 0.1,
    cfg: IMMConfig | None = None,
) -> dict[str, np.ndarray]:
    """Run IMM online; at each valid end-of-window index emit a forecast.

    Returns dict with keys:
      filtered_pos (T,3), forecasts (T,H,3) displacements, modes (T,3)
    """
    cfg = cfg or IMMConfig(dt=dt)
    imm = IMMFilter(cfg)
    t_len = len(positions_meas)
    filtered = np.full((t_len, 3), np.nan)
    forecasts = np.full((t_len, horizon, 3), np.nan)
    modes = np.full((t_len, 3), np.nan)

    for i in range(t_len):
        z = positions_meas[i] if mask[i] and np.all(np.isfinite(positions_meas[i])) else None
        if not imm._initialized and z is None:
            continue
        if not imm._initialized and z is not None:
            imm.initialize(z)
            filtered[i] = z
            modes[i] = imm.mu
            forecasts[i] = imm.forecast_displacements(horizon, dt=dt)
            continue
        imm.step(z, dt=dt)
        filtered[i] = imm.combined_position()
        modes[i] = imm.mu.copy()
        forecasts[i] = imm.forecast_displacements(horizon, dt=dt)
    return {"filtered_pos": filtered, "forecasts": forecasts, "modes": modes}


def imm_predict_window(
    hist_pos: np.ndarray,
    hist_mask: np.ndarray,
    *,
    horizon: int = 20,
    dt: float = 0.1,
    cfg: IMMConfig | None = None,
) -> np.ndarray:
    """Fit IMM on one history window and return (H,3) displacement forecast."""
    cfg = cfg or IMMConfig(dt=dt)
    imm = IMMFilter(cfg)
    for i in range(len(hist_pos)):
        z = hist_pos[i] if hist_mask[i] and np.all(np.isfinite(hist_pos[i])) else None
        if not imm._initialized:
            if z is not None:
                imm.initialize(z)
            continue
        imm.step(z, dt=dt)
    if not imm._initialized:
        return np.zeros((horizon, 3), dtype=np.float64)
    return imm.forecast_displacements(horizon, dt=dt)
