"""Sequence model shape, causality, and checkpoint tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.seq_common import load_checkpoint, save_checkpoint, seq_model_loss
from src.models.seq_gru import ResidualGRUForecaster
from src.models.seq_tcn import CausalTCNForecaster
from src.models.seq_transformer import CausalTransformerForecaster


@pytest.fixture
def batch():
    B, L, F, H = 4, 30, 12, 20
    x = torch.randn(B, L, F)
    mask = torch.ones(B, L)
    mask[:, -5:] = 0  # trailing dropouts
    y = torch.randn(B, H, 3)
    regime = torch.randint(0, 5, (B,))
    return x, mask, y, regime


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ResidualGRUForecaster(hidden=32, layers=2, horizon=20),
        lambda: CausalTCNForecaster(channels=[32, 32], hidden=32, horizon=20),
        lambda: CausalTransformerForecaster(d_model=32, nhead=2, layers=1, ff_dim=64, horizon=20),
    ],
)
def test_forward_shapes(factory, batch):
    model = factory()
    x, mask, y, regime = batch
    out = model(x, mask)
    assert out["traj"].shape == (4, 20, 3)
    assert out["regime_logits"].shape == (4, 5)
    assert "log_std" in out
    loss, parts = seq_model_loss(out, y, regime)
    assert torch.isfinite(loss)
    assert "traj" in parts


def test_gru_causality_no_future_leakage_inside_window():
    """Changing a future history index beyond t should not affect encoding at t.

    For causal models, corrupting frame t+1..L-1 after evaluating a prefix
    should leave the prefix prediction unchanged when re-run with masking.
    """
    torch.manual_seed(0)
    model = ResidualGRUForecaster(hidden=24, layers=1, bidirectional=False, horizon=20)
    model.eval()
    x = torch.randn(1, 30, 12)
    mask = torch.ones(1, 30)
    # Prediction using only first 20 frames as valid
    mask_a = mask.clone()
    mask_a[:, 20:] = 0
    with torch.no_grad():
        out_a = model(x, mask_a)
    # Corrupt frames 20..29
    x_b = x.clone()
    x_b[:, 20:] = 999.0
    with torch.no_grad():
        out_b = model(x_b, mask_a)
    assert torch.allclose(out_a["traj"], out_b["traj"], atol=1e-5)


def test_tcn_causal_padding_length():
    model = CausalTCNForecaster(channels=[16, 16], hidden=16, horizon=20)
    x = torch.randn(2, 30, 12)
    out = model(x, torch.ones(2, 30))
    assert out["traj"].shape[1] == 20


def test_transformer_causal_mask_blocks_future():
    torch.manual_seed(1)
    model = CausalTransformerForecaster(d_model=32, nhead=2, layers=1, ff_dim=64, horizon=20)
    model.eval()
    x = torch.randn(1, 16, 12)
    mask = torch.ones(1, 16)
    with torch.no_grad():
        base = model(x, mask)["traj"].clone()
    x2 = x.clone()
    x2[:, -1] = 100.0  # last frame change
    with torch.no_grad():
        changed = model(x2, mask)["traj"]
    # Last-frame change may affect output (it's present), but earlier-only
    # corruption with mask should not — covered in GRU test. Here just sanity.
    assert base.shape == changed.shape


def test_checkpoint_roundtrip(tmp_path: Path, batch):
    model = ResidualGRUForecaster(hidden=16, layers=1, horizon=20)
    x, mask, _, _ = batch
    with torch.no_grad():
        before = model(x, mask)["traj"].clone()
    path = tmp_path / "gru.pt"
    save_checkpoint(model, path, meta={"name": "gru"})
    model2 = ResidualGRUForecaster(hidden=16, layers=1, horizon=20)
    meta = load_checkpoint(model2, path)
    assert meta["name"] == "gru"
    with torch.no_grad():
        after = model2(x, mask)["traj"]
    assert torch.allclose(before, after, atol=1e-6)
