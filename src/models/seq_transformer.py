"""Lightweight causal Micro-Transformer with missingness-aware embeddings."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.models.seq_common import TrajectoryHead


class MissingnessEmbedding(nn.Module):
    """Add learned embeddings for valid vs dropped radar ticks."""

    def __init__(self, d_model: int):
        super().__init__()
        self.valid = nn.Parameter(torch.zeros(d_model))
        self.dropped = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.valid, std=0.02)
        nn.init.normal_(self.dropped, std=0.02)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask: (B, L) True/1 = valid
        m = mask.to(dtype=x.dtype).unsqueeze(-1)
        return x + m * self.valid + (1.0 - m) * self.dropped


class CausalTransformerForecaster(nn.Module):
    """Tiny encoder-only Transformer with causal attention over history."""

    def __init__(
        self,
        input_dim: int = 12,
        d_model: int = 128,
        nhead: int = 4,
        layers: int = 3,
        ff_dim: int = 256,
        dropout: float = 0.1,
        horizon: int = 20,
        max_len: int = 64,
        with_uncertainty: bool = True,
        num_regimes: int = 5,
    ):
        super().__init__()
        self.horizon = horizon
        self.d_model = d_model
        self.input_proj = nn.Linear(input_dim, d_model)
        self.miss = MissingnessEmbedding(d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.head = TrajectoryHead(
            d_model, horizon, num_regimes=num_regimes, with_uncertainty=with_uncertainty
        )

    def _causal_mask(self, L: int, device: torch.device) -> torch.Tensor:
        # True means "ignore" in PyTorch transformer masks when using src_mask float?
        # For TransformerEncoder, attn mask should be additive or boolean depending on version.
        # Use float mask with -inf above diagonal for causality.
        mask = torch.full((L, L), float("-inf"), device=device)
        mask = torch.triu(mask, diagonal=1)
        return mask

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        B, L, _ = x.shape
        # Mild scaling (full sqrt(d_model) was unstable on mixed UAV corpora)
        h = self.input_proj(x) * 0.5
        if mask is None:
            mask = torch.ones(B, L, device=x.device, dtype=x.dtype)
        h = self.miss(h, mask)
        h = h + self.pos[:, :L, :]
        h = torch.nan_to_num(h, nan=0.0, posinf=10.0, neginf=-10.0)
        # key_padding_mask: True for pads to ignore — inverted validity
        key_pad = mask < 0.5
        # Bool causal mask (same type as key_padding_mask)
        causal_bool = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        enc = self.encoder(h, mask=causal_bool, src_key_padding_mask=key_pad)
        # Use last valid token
        lengths = mask.sum(dim=1).long().clamp(min=1)
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, enc.size(-1))
        last = enc.gather(1, idx).squeeze(1)
        last = torch.nan_to_num(last, nan=0.0, posinf=10.0, neginf=-10.0)
        out = self.head(last)
        vel_idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, 3)
        last_vel = x[:, :, 3:6].gather(1, vel_idx).squeeze(1)
        last_vel = torch.nan_to_num(last_vel, nan=0.0, posinf=50.0, neginf=-50.0)
        dt = 0.1
        steps = torch.arange(1, self.horizon + 1, device=x.device, dtype=x.dtype)
        prior = steps.view(1, -1, 1) * dt * last_vel.unsqueeze(1)
        out["traj"] = torch.nan_to_num(out["traj"] + prior, nan=0.0, posinf=1e3, neginf=-1e3)
        return out
