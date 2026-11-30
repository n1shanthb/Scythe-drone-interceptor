"""Train / evaluate Milestone-2 and Milestone-3 models.

Examples:
  python -m scripts.train_all --milestone 2
  python -m scripts.train_all --milestone 3 --models gru tcn transformer
  python -m scripts.train_all --milestone all
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.guidance.metrics import summarize_forecast  # noqa: E402
from src.models.classical import ClassicalBundle, train_classical  # noqa: E402
from src.models.kalman_imm import IMMConfig, imm_predict_window  # noqa: E402
from src.models.seq_common import NumpyWindowDataset, SeqTrainConfig, pick_device  # noqa: E402
from src.models.seq_train import (  # noqa: E402
    build_seq_model,
    evaluate_seq_model,
    train_seq_model,
)
from src.utils.io import load_yaml, save_json, set_seed  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def _load_split(processed_dir: Path, split: str) -> dict[str, np.ndarray]:
    path = processed_dir / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run: python -m scripts.build_dataset")
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def _stratified_indices(regime: np.ndarray, max_n: int, seed: int) -> np.ndarray:
    n = len(regime)
    if max_n <= 0 or n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(regime, return_counts=True)
    # Guarantee at least one of each present class, then fill proportionally
    take = {int(c): 1 for c in classes}
    remaining = max_n - len(classes)
    if remaining > 0:
        weights = counts / counts.sum()
        extra = rng.multinomial(remaining, weights)
        for c, e in zip(classes, extra):
            take[int(c)] = min(int(counts[classes.tolist().index(c)]), 1 + int(e))
    # Adjust if overshoot due to mins
    total = sum(take.values())
    while total > max_n:
        k = max(take, key=take.get)
        if take[k] > 1:
            take[k] -= 1
            total -= 1
        else:
            break
    parts = []
    for c, k in take.items():
        cand = np.where(regime == c)[0]
        parts.append(rng.choice(cand, size=min(k, len(cand)), replace=False))
    return np.concatenate(parts)


def _eval_imm(
    X: np.ndarray,
    mask: np.ndarray,
    y: np.ndarray,
    *,
    dt: float,
    horizon: int,
    max_samples: int | None,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = np.arange(n)
    if max_samples is not None and n > max_samples:
        idx = rng.choice(n, size=max_samples, replace=False)
    preds, truths = [], []
    t0 = time.perf_counter()
    cfg = IMMConfig(dt=dt)
    for i in idx:
        pred = imm_predict_window(
            X[i, :, :3], mask[i] > 0.5, horizon=horizon, dt=dt, cfg=cfg
        )
        preds.append(pred)
        truths.append(y[i])
    latency = (time.perf_counter() - t0) * 1000.0 / max(len(idx), 1)
    return summarize_forecast(np.stack(preds), np.stack(truths), latency_ms=latency)


def _eval_classical(
    bundle: ClassicalBundle,
    X: np.ndarray,
    mask: np.ndarray,
    y: np.ndarray,
    regime: np.ndarray,
    *,
    max_samples: int | None,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = np.arange(n)
    if max_samples is not None and n > max_samples:
        idx = rng.choice(n, size=max_samples, replace=False)
    Xs, ms, ys, rs = X[idx], mask[idx], y[idx], regime[idx]
    t0 = time.perf_counter()
    pred = bundle.predict_future(Xs, ms)
    regimes = bundle.predict_regime(Xs, ms)
    latency = (time.perf_counter() - t0) * 1000.0 / max(len(idx), 1)
    return summarize_forecast(
        pred, ys, regimes_true=rs, regimes_pred=regimes, latency_ms=latency
    )


def run_milestone2(
    *,
    cfg: dict,
    model_cfg: dict,
    train: dict,
    test: dict,
    artifacts_dir: Path,
    models: list[str],
    max_train: int,
    max_eval: int | None,
    seed: int,
) -> dict:
    dt = float(cfg["frames"]["dt"])
    horizon = int(cfg["window"]["horizon"])
    results: dict = {"models": {}}
    classical_cfg = model_cfg.get("classical", {})

    # Stratified train subset for classical/SVM stability
    tr_idx = _stratified_indices(train["regime"], max_train, seed)
    Xtr = train["x"][tr_idx]
    Mtr = train["mask"][tr_idx]
    Ytr = train["y"][tr_idx]
    Rtr = train["regime"][tr_idx]
    print(f"[m2] stratified train windows={len(Xtr)} (cap={max_train})")

    if "imm" in models:
        print("[eval] IMM-EKF ...")
        imm_res = _eval_imm(
            test["x"],
            test["mask"],
            test["y"],
            dt=dt,
            horizon=horizon,
            max_samples=max_eval,
            seed=seed,
        )
        results["models"]["imm_ekf"] = imm_res
        print(
            f"  IMM ADE={imm_res['ade_m']:.3f} FDE={imm_res['fde_m']:.3f} "
            f"lat={imm_res['latency_ms']:.2f}ms"
        )

    for name in models:
        if name == "imm":
            continue
        print(f"[train] {name} ...")
        t0 = time.perf_counter()
        # SVM gets same 15k cap but can be slower — still required
        bundle = train_classical(
            name,  # type: ignore[arg-type]
            Xtr,
            Mtr,
            Ytr,
            Rtr,
            cfg=classical_cfg,
            dt=dt,
            max_train_samples=None,  # already stratified/capped
            seed=seed,
        )
        train_s = time.perf_counter() - t0
        out_path = artifacts_dir / f"classical_{name}.joblib"
        bundle.save(out_path)
        ev = _eval_classical(
            bundle,
            test["x"],
            test["mask"],
            test["y"],
            test["regime"],
            max_samples=None if max_eval is None else max_eval,
            seed=seed + 1,
        )
        ev["train_seconds"] = train_s
        results["models"][name] = ev
        print(
            f"  {name} ADE={ev['ade_m']:.3f} FDE={ev['fde_m']:.3f} "
            f"regime_acc={ev.get('regime_acc', 0):.3f} lat={ev['latency_ms']:.2f}ms"
        )

    path = artifacts_dir / "milestone2_metrics.json"
    save_json(path, results)
    print(f"[done] wrote {path}")
    return results


def run_milestone3(
    *,
    cfg: dict,
    model_cfg: dict,
    train: dict,
    val: dict,
    test: dict,
    artifacts_dir: Path,
    models: list[str],
    max_train: int,
    seed: int,
) -> dict:
    seq_yaml = model_cfg.get("sequence_dl", {})
    device = pick_device(True)
    seq_cfg = SeqTrainConfig(
        input_dim=int(seq_yaml.get("input_dim", 12)),
        history_len=int(seq_yaml.get("history_len", 30)),
        horizon=int(seq_yaml.get("horizon", 20)),
        hidden=int(seq_yaml.get("hidden", 128)),
        dropout=float(seq_yaml.get("dropout", 0.1)),
        batch_size=int(seq_yaml.get("batch_size", 256 if device.type == "cuda" else 128)),
        lr=float(seq_yaml.get("lr", 1e-3)),
        epochs=int(seq_yaml.get("epochs", 25)),
        amp_fp16=bool(seq_yaml.get("amp_fp16", True)),
        patience=int(seq_yaml.get("patience", 5)),
        device="cuda" if device.type == "cuda" else "cpu",
    )
    print(f"[m3] device={device} batch={seq_cfg.batch_size} amp={seq_cfg.amp_fp16}")

    results: dict = {"models": {}, "device": str(device)}
    name_map = {
        "gru": "gru",
        "seq_gru": "gru",
        "tcn": "tcn",
        "seq_tcn": "tcn",
        "transformer": "transformer",
        "seq_transformer": "transformer",
    }
    for raw_name in models:
        name = name_map.get(raw_name, raw_name)
        if name not in ("gru", "tcn", "transformer"):
            continue
        print(f"[train] seq/{name} ...")
        model, train_info = train_seq_model(
            name,
            train,
            val,
            model_cfg=seq_yaml,
            seq_cfg=seq_cfg,
            artifacts_dir=artifacts_dir,
            max_train=max_train,
            seed=seed,
        )
        test_loader = DataLoader(
            NumpyWindowDataset(test["x"], test["mask"], test["y"], test["regime"]),
            batch_size=seq_cfg.batch_size,
            shuffle=False,
            num_workers=0,
        )
        ev = evaluate_seq_model(model, test_loader, device)
        ev["train_info"] = {
            "checkpoint": train_info["checkpoint"],
            "best_val_ade": train_info["best_val_ade"],
            "epochs_ran": len(train_info["history"]),
        }
        results["models"][name] = ev
        print(
            f"  {name} ADE={ev['ade_m']:.3f} FDE={ev['fde_m']:.3f} "
            f"reg_acc={ev.get('regime_acc', 0):.3f} "
            f"f1={ev.get('regime_f1_macro', 0):.3f} lat={ev['latency_ms']:.2f}ms"
        )

    path = artifacts_dir / "milestone3_metrics.json"
    save_json(path, results)
    print(f"[done] wrote {path}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--model-config", type=Path, default=ROOT / "configs" / "model_grid.yaml"
    )
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument(
        "--milestone",
        choices=["2", "3", "all"],
        default="all",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of models. Defaults depend on milestone.",
    )
    parser.add_argument("--max-train", type=int, default=15000)
    parser.add_argument(
        "--max-eval",
        type=int,
        default=0,
        help="Cap eval samples; 0 = full test split",
    )
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    model_cfg = load_yaml(args.model_config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    train = _load_split(args.processed_dir, "train")
    val = _load_split(args.processed_dir, "val")
    test = _load_split(args.processed_dir, "test")
    print(
        f"[data] train={len(train['x'])} val={len(val['x'])} test={len(test['x'])} "
        f"L={train['x'].shape[1]} H={train['y'].shape[1]}"
    )

    max_eval = None if args.max_eval <= 0 else args.max_eval

    if args.milestone in ("2", "all"):
        m2_models = args.models or ["imm", "xgboost", "random_forest", "svm"]
        # Filter to m2 names if user passed mixed list
        m2_models = [m for m in m2_models if m in ("imm", "xgboost", "random_forest", "svm")]
        if not m2_models:
            m2_models = ["imm", "xgboost", "random_forest", "svm"]
        run_milestone2(
            cfg=cfg,
            model_cfg=model_cfg,
            train=train,
            test=test,
            artifacts_dir=args.artifacts_dir,
            models=m2_models,
            max_train=args.max_train,
            max_eval=max_eval,
            seed=seed,
        )

    if args.milestone in ("3", "all"):
        m3_models = args.models or ["gru", "tcn", "transformer"]
        m3_models = [
            m
            for m in m3_models
            if m in ("gru", "tcn", "transformer", "seq_gru", "seq_tcn", "seq_transformer")
        ]
        if not m3_models:
            m3_models = ["gru", "tcn", "transformer"]
        run_milestone3(
            cfg=cfg,
            model_cfg=model_cfg,
            train=train,
            val=val,
            test=test,
            artifacts_dir=args.artifacts_dir,
            models=m3_models,
            max_train=args.max_train,
            seed=seed,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
