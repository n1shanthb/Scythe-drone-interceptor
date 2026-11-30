"""Flight-grouped sliding windows with strict anti-leakage splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from src.data.loaders import FlightTrajectory
from src.data.radar_sim import RadarObservation
from src.utils.coords import target_body_frame


@dataclass
class WindowSample:
    """One causally valid training/eval window."""

    source_flight_id: str
    split: str
    # History (L, F) model inputs in target-body frame + sensor features
    x_hist: np.ndarray
    mask_hist: np.ndarray  # (L,)
    # Future true displacements in the same body frame (H, 3)
    y_future: np.ndarray
    # Majority regime over future horizon (or last history tick)
    regime: int
    t_end: float
    meta: dict


FEATURE_NAMES = [
    "local_dx",
    "local_dy",
    "local_dz",
    "vx",
    "vy",
    "vz",
    "r_norm",
    "vr",
    "mask",
    "dt_gap",
    "sin_el",
    "cos_el",
]


def _fill_meas_for_features(obs: RadarObservation) -> np.ndarray:
    """Forward-fill measured positions for feature construction (causal)."""
    pos = obs.position_meas.copy()
    mask = obs.mask
    last = np.zeros(3, dtype=np.float64)
    # Seed with first true position if early dropouts
    if not mask[0]:
        last = obs.position_true[0].copy()
    filled = np.zeros_like(obs.position_true)
    for i in range(len(pos)):
        if mask[i] and np.all(np.isfinite(pos[i])):
            last = pos[i]
        filled[i] = last
    return filled


def build_windows_for_flight(
    flight: FlightTrajectory,
    obs: RadarObservation,
    *,
    history_len: int = 30,
    horizon: int = 20,
    stride: int = 5,
    dt: float = 0.1,
    split: str = "train",
) -> list[WindowSample]:
    """Create sliding windows. Targets use ground-truth future only."""
    if flight.source_flight_id != obs.source_flight_id:
        raise ValueError("Flight / observation id mismatch")

    n = flight.n_frames
    need = history_len + horizon
    if n < need:
        return []

    filled = _fill_meas_for_features(obs)
    samples: list[WindowSample] = []

    for end in range(history_len - 1, n - horizon, stride):
        start = end - history_len + 1
        fut_slice = slice(end + 1, end + 1 + horizon)
        hist_slice = slice(start, end + 1)

        hist_pos_meas = filled[hist_slice]
        hist_mask = obs.mask[hist_slice].astype(np.float64)
        # Velocity from causal finite diff on filled meas
        hist_vel = np.zeros_like(hist_pos_meas)
        hist_vel[1:] = (hist_pos_meas[1:] - hist_pos_meas[:-1]) / dt
        hist_vel[0] = hist_vel[1] if history_len > 1 else 0.0

        local_pos, _, _ = target_body_frame(hist_pos_meas, hist_vel[-1])
        # Rotate velocities into same yaw frame via body axes of last tick
        # Recompute yaw consistently
        _, R, _ = target_body_frame(hist_pos_meas, hist_vel[-1])
        local_vel = hist_vel @ R.T

        r = np.linalg.norm(hist_pos_meas, axis=1)
        r_norm = r / max(float(np.max(r)), 1.0)
        vr = obs.vr_mps[hist_slice].copy()
        vr[~obs.mask[hist_slice]] = 0.0
        # Replace NaN vr
        vr = np.nan_to_num(vr, nan=0.0)

        el = obs.el_rad[hist_slice].copy()
        el = np.nan_to_num(el, nan=0.0)
        dt_gap = obs.time_since_hit[hist_slice]

        x = np.column_stack(
            [
                local_pos[:, 0],
                local_pos[:, 1],
                local_pos[:, 2],
                local_vel[:, 0],
                local_vel[:, 1],
                local_vel[:, 2],
                r_norm,
                vr,
                hist_mask,
                dt_gap,
                np.sin(el),
                np.cos(el),
            ]
        ).astype(np.float64)

        # Future ground-truth positions in the same body frame (origin = last hist)
        fut_true = flight.position[fut_slice]
        origin = hist_pos_meas[-1]
        fut_centered = fut_true - origin
        y_future = (fut_centered @ R.T).astype(np.float64)

        regime = int(np.bincount(flight.regime[fut_slice]).argmax())

        samples.append(
            WindowSample(
                source_flight_id=flight.source_flight_id,
                split=split,
                x_hist=x,
                mask_hist=hist_mask,
                y_future=y_future,
                regime=regime,
                t_end=float(flight.t[end]),
                meta={"end_idx": end},
            )
        )
    return samples


def group_split_flight_ids(
    flight_ids: Sequence[str],
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, str]:
    """Map each unique flight_id to train/val/test with no overlap.

    Uses nested GroupShuffleSplit so groups never cross splits.
    """
    ids = np.asarray(sorted(set(flight_ids)))
    if len(ids) < 3:
        # Degenerate: put one each if possible
        mapping = {}
        slots = ["train", "val", "test"]
        for i, fid in enumerate(ids):
            mapping[str(fid)] = slots[min(i, 2)]
        return mapping

    if not np.isclose(train_frac + val_frac + test_frac, 1.0, atol=1e-6):
        raise ValueError("train/val/test fractions must sum to 1")

    y = np.zeros(len(ids))
    groups = ids
    # First peel off test
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    train_val_idx, test_idx = next(gss_test.split(ids, y, groups))
    # Then peel val from remaining
    remaining = ids[train_val_idx]
    val_ratio_of_remaining = val_frac / max(train_frac + val_frac, 1e-9)
    gss_val = GroupShuffleSplit(
        n_splits=1, test_size=val_ratio_of_remaining, random_state=seed + 1
    )
    y2 = np.zeros(len(remaining))
    tr_idx, va_idx = next(gss_val.split(remaining, y2, remaining))

    mapping: dict[str, str] = {}
    for fid in ids[test_idx]:
        mapping[str(fid)] = "test"
    for fid in remaining[va_idx]:
        mapping[str(fid)] = "val"
    for fid in remaining[tr_idx]:
        mapping[str(fid)] = "train"
    return mapping


def assert_no_flight_leakage(
    samples: Sequence[WindowSample],
) -> dict[str, set[str]]:
    """Raise if any source_flight_id appears in more than one split."""
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for s in samples:
        if s.split not in by_split:
            by_split[s.split] = set()
        by_split[s.split].add(s.source_flight_id)

    train, val, test = by_split.get("train", set()), by_split.get("val", set()), by_split.get(
        "test", set()
    )
    leaks = []
    if train & val:
        leaks.append(f"train∩val={train & val}")
    if train & test:
        leaks.append(f"train∩test={train & test}")
    if val & test:
        leaks.append(f"val∩test={val & test}")
    if leaks:
        raise AssertionError("Flight-ID leakage detected: " + "; ".join(leaks))
    return by_split


def windows_to_arrays(
    samples: Sequence[WindowSample],
) -> dict[str, Any]:
    """Stack windows into contiguous arrays for classical/DL training."""
    if not samples:
        return {
            "x": np.zeros((0, 0, len(FEATURE_NAMES))),
            "y": np.zeros((0, 0, 3)),
            "mask": np.zeros((0, 0)),
            "regime": np.zeros((0,), dtype=np.int64),
            "flight_ids": np.array([], dtype=object),
            "feature_names": FEATURE_NAMES,
        }
    x = np.stack([s.x_hist for s in samples], axis=0)
    y = np.stack([s.y_future for s in samples], axis=0)
    mask = np.stack([s.mask_hist for s in samples], axis=0)
    regime = np.asarray([s.regime for s in samples], dtype=np.int64)
    flight_ids = np.asarray([s.source_flight_id for s in samples], dtype=object)
    return {
        "x": x,
        "y": y,
        "mask": mask,
        "regime": regime,
        "flight_ids": flight_ids,
        "feature_names": FEATURE_NAMES,
    }
