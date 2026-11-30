"""Shared sequence-model utilities: losses, heads, checkpointing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


NUM_REGIMES = 5


def huber_trajectory_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    delta: float = 1.0,
) -> torch.Tensor:
    """Smooth L1 / Huber over (B, H, 3) trajectory deltas."""
    return F.smooth_l1_loss(pred, target, beta=delta)


def gaussian_nll_loss(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Optional calibrated uncertainty head loss."""
    var = torch.exp(2.0 * log_std).clamp_min(1e-6)
    return 0.5 * (torch.log(var) + (target - mean) ** 2 / var).mean()


@dataclass
class SeqTrainConfig:
    input_dim: int = 12
    history_len: int = 30
    horizon: int = 20
    hidden: int = 128
    dropout: float = 0.1
    batch_size: int = 256
    lr: float = 1e-3
    epochs: int = 25
    amp_fp16: bool = True
    patience: int = 5
    num_regimes: int = NUM_REGIMES
    huber_delta: float = 1.0
    regime_loss_weight: float = 0.35
    uncertainty_loss_weight: float = 0.05
    device: str = "cuda"


class TrajectoryHead(nn.Module):
    """Predict future displacements + optional log-std + regime logits."""

    def __init__(
        self,
        hidden: int,
        horizon: int,
        num_regimes: int = NUM_REGIMES,
        with_uncertainty: bool = True,
    ):
        super().__init__()
        self.horizon = horizon
        self.with_uncertainty = with_uncertainty
        self.traj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, horizon * 3),
        )
        self.regime = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, num_regimes),
        )
        self.uncert = (
            nn.Linear(hidden, horizon * 3) if with_uncertainty else None
        )

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        # h: (B, hidden)
        traj = self.traj(h).view(-1, self.horizon, 3)
        out: dict[str, torch.Tensor] = {
            "traj": traj,
            "regime_logits": self.regime(h),
        }
        if self.uncert is not None:
            out["log_std"] = self.uncert(h).view(-1, self.horizon, 3).clamp(-4.0, 2.0)
        return out


def seq_model_loss(
    outputs: dict[str, torch.Tensor],
    y: torch.Tensor,
    regime: torch.Tensor,
    *,
    huber_delta: float = 1.0,
    regime_w: float = 0.35,
    uncert_w: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    traj_loss = huber_trajectory_loss(outputs["traj"], y, delta=huber_delta)
    # Detach traj features path is already separate head; CE on regime
    regime_loss = F.cross_entropy(outputs["regime_logits"], regime.long())
    loss = traj_loss + regime_w * regime_loss
    parts = {
        "traj": float(traj_loss.detach().cpu()),
        "regime": float(regime_loss.detach().cpu()),
    }
    if "log_std" in outputs and uncert_w > 0:
        # Stop uncertainty gradients from fighting the mean head too hard
        nll = gaussian_nll_loss(outputs["traj"].detach(), outputs["log_std"], y)
        loss = loss + uncert_w * nll
        parts["nll"] = float(nll.detach().cpu())
    parts["total"] = float(loss.detach().cpu())
    return loss, parts


def save_checkpoint(model: nn.Module, path: str | Path, meta: dict[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, path)


def load_checkpoint(model: nn.Module, path: str | Path, map_location: str | None = None) -> dict:
    ckpt = torch.load(path, map_location=map_location or "cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return ckpt.get("meta", {})


class NumpyWindowDataset(torch.utils.data.Dataset):
    def __init__(self, x: np.ndarray, mask: np.ndarray, y: np.ndarray, regime: np.ndarray):
        self.x = np.asarray(x, dtype=np.float32)
        self.mask = np.asarray(mask, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.float32)
        self.regime = np.asarray(regime, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # Channel-last features; mask already in feature dim 8 usually,
        # but we also pass explicit mask for embedding models.
        return {
            "x": torch.from_numpy(self.x[idx]),
            "mask": torch.from_numpy(self.mask[idx]),
            "y": torch.from_numpy(self.y[idx]),
            "regime": torch.tensor(self.regime[idx], dtype=torch.long),
        }


def pick_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
