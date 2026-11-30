"""Residual Causal / Bi-GRU sequence forecaster."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.seq_common import TrajectoryHead


class ResidualGRUForecaster(nn.Module):
    """Causal GRU encoder with residual skip from last observed velocity.

    Uses unidirectional GRU by default (causal). Set bidirectional=True for
    Residual Bi-GRU over the *history window only* (still no future leakage
    because the window ends at present).
    """

    def __init__(
        self,
        input_dim: int = 12,
        hidden: int = 128,
        layers: int = 3,
        dropout: float = 0.1,
        horizon: int = 20,
        bidirectional: bool = False,
        with_uncertainty: bool = True,
        num_regimes: int = 5,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.input_proj = nn.Linear(input_dim, hidden)
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        enc_dim = hidden * (2 if bidirectional else 1)
        self.fuse = nn.Linear(enc_dim, hidden)
        self.head = TrajectoryHead(
            hidden, horizon, num_regimes=num_regimes, with_uncertainty=with_uncertainty
        )
        # Residual CV prior from last velocity (features 3:6)
        self.horizon = horizon

    def encode(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, L, F)
        h = torch.relu(self.input_proj(x))
        if mask is not None:
            # Zero-out dropped timesteps in feature space (causal masking)
            h = h * mask.unsqueeze(-1).to(h.dtype)
        out, _ = self.gru(h)
        # Last valid step: if mask provided, gather last True; else last index
        if mask is not None:
            lengths = mask.sum(dim=1).long().clamp(min=1)
            idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, out.size(-1))
            last = out.gather(1, idx).squeeze(1)
        else:
            last = out[:, -1]
        return torch.relu(self.fuse(last))

    def _last_valid_vel(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return x[:, -1, 3:6]
        lengths = mask.sum(dim=1).long().clamp(min=1)
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, 3)
        return x[:, :, 3:6].gather(1, idx).squeeze(1)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        enc = self.encode(x, mask)
        out = self.head(enc)
        # Residual: add CV rollout from last *valid* velocity
        last_vel = self._last_valid_vel(x, mask)
        dt = 0.1
        steps = torch.arange(1, self.horizon + 1, device=x.device, dtype=x.dtype)
        prior = steps.view(1, -1, 1) * dt * last_vel.unsqueeze(1)
        out["traj"] = out["traj"] + prior
        return out
