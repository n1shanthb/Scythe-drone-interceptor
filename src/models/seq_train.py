"""FP16 training loop for sequence forecasters (GTX 1650 friendly)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.guidance.metrics import ade, fde, summarize_forecast
from src.models.seq_common import (
    NumpyWindowDataset,
    SeqTrainConfig,
    load_checkpoint,
    pick_device,
    save_checkpoint,
    seq_model_loss,
)
from src.models.seq_gru import ResidualGRUForecaster
from src.models.seq_tcn import CausalTCNForecaster
from src.models.seq_transformer import CausalTransformerForecaster


def build_seq_model(name: str, cfg: dict, seq_cfg: SeqTrainConfig) -> torch.nn.Module:
    if name in ("gru", "seq_gru"):
        g = cfg.get("gru", {})
        return ResidualGRUForecaster(
            input_dim=seq_cfg.input_dim,
            hidden=int(g.get("hidden", seq_cfg.hidden)),
            layers=int(g.get("layers", 3)),
            dropout=seq_cfg.dropout,
            horizon=seq_cfg.horizon,
            bidirectional=bool(g.get("bidirectional", False)),
        )
    if name in ("tcn", "seq_tcn"):
        t = cfg.get("tcn", {})
        return CausalTCNForecaster(
            input_dim=seq_cfg.input_dim,
            channels=list(t.get("channels", [64, 128, 128, 128])),
            kernel_size=int(t.get("kernel_size", 3)),
            dropout=seq_cfg.dropout,
            horizon=seq_cfg.horizon,
            hidden=seq_cfg.hidden,
        )
    if name in ("transformer", "seq_transformer"):
        tr = cfg.get("transformer", {})
        return CausalTransformerForecaster(
            input_dim=seq_cfg.input_dim,
            d_model=int(tr.get("d_model", seq_cfg.hidden)),
            nhead=int(tr.get("nhead", 4)),
            layers=int(tr.get("layers", 3)),
            ff_dim=int(tr.get("ff_dim", 256)),
            dropout=seq_cfg.dropout,
            horizon=seq_cfg.horizon,
        )
    raise ValueError(f"Unknown sequence model: {name}")


@torch.no_grad()
def evaluate_seq_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    preds, truths, regimes_t, regimes_p = [], [], [], []
    t0 = time.perf_counter()
    n = 0
    for batch in loader:
        x = batch["x"].to(device)
        mask = batch["mask"].to(device)
        y = batch["y"].to(device)
        regime = batch["regime"].to(device)
        out = model(x, mask)
        preds.append(out["traj"].cpu().numpy())
        truths.append(y.cpu().numpy())
        regimes_t.append(regime.cpu().numpy())
        regimes_p.append(out["regime_logits"].argmax(dim=-1).cpu().numpy())
        n += len(x)
    latency = (time.perf_counter() - t0) * 1000.0 / max(n, 1)
    pred = np.concatenate(preds, axis=0)
    truth = np.concatenate(truths, axis=0)
    rt = np.concatenate(regimes_t, axis=0)
    rp = np.concatenate(regimes_p, axis=0)
    summary = summarize_forecast(pred, truth, regimes_true=rt, regimes_pred=rp, latency_ms=latency)
    summary["regime_f1_macro"] = float(f1_score(rt, rp, average="macro", zero_division=0))
    return summary


def train_seq_model(
    name: str,
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    *,
    model_cfg: dict,
    seq_cfg: SeqTrainConfig | None = None,
    artifacts_dir: Path | str = "artifacts",
    max_train: int | None = None,
    seed: int = 42,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    seq_cfg = seq_cfg or SeqTrainConfig()
    device = pick_device(seq_cfg.device == "cuda" or seq_cfg.device.startswith("cuda"))
    # Auto-tune batch for 4GB VRAM
    if device.type == "cuda":
        try:
            props = torch.cuda.get_device_properties(0)
            if props.total_memory < 5 * (1024**3) and seq_cfg.batch_size > 192:
                seq_cfg.batch_size = 128
        except Exception:  # noqa: BLE001
            seq_cfg.batch_size = min(seq_cfg.batch_size, 128)

    rng = np.random.default_rng(seed)
    Xtr, Mtr, Ytr, Rtr = (
        train_data["x"],
        train_data["mask"],
        train_data["y"],
        train_data["regime"],
    )
    if max_train is not None and len(Xtr) > max_train:
        # Stratified by regime
        idx_parts = []
        classes = np.unique(Rtr)
        per = max(1, max_train // max(len(classes), 1))
        for c in classes:
            cand = np.where(Rtr == c)[0]
            take = min(len(cand), per)
            idx_parts.append(rng.choice(cand, size=take, replace=False))
        idx = np.concatenate(idx_parts)
        if len(idx) > max_train:
            idx = rng.choice(idx, size=max_train, replace=False)
        Xtr, Mtr, Ytr, Rtr = Xtr[idx], Mtr[idx], Ytr[idx], Rtr[idx]

    train_ds = NumpyWindowDataset(Xtr, Mtr, Ytr, Rtr)
    val_ds = NumpyWindowDataset(
        val_data["x"], val_data["mask"], val_data["y"], val_data["regime"]
    )
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=seq_cfg.batch_size, shuffle=True, num_workers=0, pin_memory=pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=seq_cfg.batch_size, shuffle=False, num_workers=0, pin_memory=pin
    )

    model = build_seq_model(name, model_cfg, seq_cfg).to(device)
    # Transformer is more sensitive; use a gentler LR
    lr = seq_cfg.lr * (0.25 if "transformer" in name else 1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and seq_cfg.amp_fp16))

    best_ade = float("inf")
    best_state = None
    patience_left = seq_cfg.patience
    history: list[dict] = []

    for epoch in range(1, seq_cfg.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            x = batch["x"].to(device)
            mask = batch["mask"].to(device)
            y = batch["y"].to(device)
            regime = batch["regime"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda" and seq_cfg.amp_fp16),
            ):
                out = model(x, mask)
                loss, parts = seq_model_loss(
                    out,
                    y,
                    regime,
                    huber_delta=seq_cfg.huber_delta,
                    regime_w=seq_cfg.regime_loss_weight,
                    uncert_w=seq_cfg.uncertainty_loss_weight,
                )
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            scaler.step(opt)
            scaler.update()
            losses.append(parts["total"])

        val_metrics = evaluate_seq_model(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_ade": val_metrics["ade_m"],
            "val_fde": val_metrics["fde_m"],
            "val_regime_acc": val_metrics.get("regime_acc", 0.0),
        }
        history.append(row)
        print(
            f"  [{name}] epoch {epoch}/{seq_cfg.epochs} "
            f"loss={row['train_loss']:.4f} ADE={row['val_ade']:.3f} "
            f"FDE={row['val_fde']:.3f} reg={row['val_regime_acc']:.3f}"
        )
        ade_val = val_metrics["ade_m"]
        if not np.isfinite(ade_val):
            patience_left -= 1
            if patience_left <= 0:
                print(f"  [{name}] early stop at epoch {epoch} (non-finite ADE)")
                break
            continue
        if ade_val < best_ade - 1e-4:
            best_ade = ade_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = seq_cfg.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"  [{name}] early stop at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    artifacts_dir = Path(artifacts_dir)
    ckpt_path = artifacts_dir / f"seq_{name}.pt"
    save_checkpoint(
        model,
        ckpt_path,
        meta={"name": name, "best_val_ade": best_ade, "history": history, "seq_cfg": seq_cfg.__dict__},
    )
    return model, {"checkpoint": str(ckpt_path), "best_val_ade": best_ade, "history": history}
