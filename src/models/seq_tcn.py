"""Dilated Causal Temporal Convolutional Network forecaster."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm

from src.models.seq_common import TrajectoryHead


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = weight_norm(
            nn.Conv1d(
                in_ch,
                out_ch,
                kernel_size,
                padding=self.padding,
                dilation=dilation,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        y = self.conv(x)
        if self.padding > 0:
            y = y[..., : -self.padding]
        return y


class TCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.relu(self.conv1(x))
        y = self.dropout(y)
        y = self.relu(self.conv2(y))
        y = self.dropout(y)
        return self.relu(x + y)


class CausalTCNForecaster(nn.Module):
    """Dilated causal TCN over history; no future-frame padding bleed."""

    def __init__(
        self,
        input_dim: int = 12,
        channels: list[int] | None = None,
        kernel_size: int = 3,
        dropout: float = 0.1,
        horizon: int = 20,
        with_uncertainty: bool = True,
        num_regimes: int = 5,
        hidden: int = 128,
    ):
        super().__init__()
        channels = channels or [64, 128, 128, 128]
        self.horizon = horizon
        self.in_proj = nn.Conv1d(input_dim, channels[0], kernel_size=1)
        blocks = []
        ch = channels[0]
        for i, out_ch in enumerate(channels):
            if out_ch != ch:
                blocks.append(nn.Conv1d(ch, out_ch, kernel_size=1))
                ch = out_ch
            blocks.append(TCNBlock(ch, kernel_size, dilation=2**i, dropout=dropout))
        self.tcn = nn.Sequential(*blocks)
        self.to_hidden = nn.Linear(ch, hidden)
        self.head = TrajectoryHead(
            hidden, horizon, num_regimes=num_regimes, with_uncertainty=with_uncertainty
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        # x: (B, L, F) -> (B, F, L)
        if mask is not None:
            x_masked = x * mask.unsqueeze(-1).to(x.dtype)
        else:
            x_masked = x
        h = self.in_proj(x_masked.transpose(1, 2))
        h = self.tcn(h)
        if mask is not None:
            lengths = mask.sum(dim=1).long().clamp(min=1)
            idx = (lengths - 1).view(-1, 1, 1).expand(-1, h.size(1), 1)
            last = h.gather(2, idx).squeeze(-1)
            vel_idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, 3)
            last_vel = x[:, :, 3:6].gather(1, vel_idx).squeeze(1)
        else:
            last = h[:, :, -1]
            last_vel = x[:, -1, 3:6]
        enc = torch.relu(self.to_hidden(last))
        out = self.head(enc)
        dt = 0.1
        steps = torch.arange(1, self.horizon + 1, device=x.device, dtype=x.dtype)
        prior = steps.view(1, -1, 1) * dt * last_vel.unsqueeze(1)
        out["traj"] = out["traj"] + prior
        return out
