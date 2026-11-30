"""Train / evaluate Milestone-2 baselines: IMM-EKF + classical ML.

Usage:
  python -m scripts.train_all
  python -m scripts.train_all --models xgboost random_forest --max-train 8000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.guidance.metrics import summarize_forecast  # noqa: E402
from src.models.classical import ClassicalBundle, train_classical  # noqa: E402
from src.models.kalman_imm import IMMConfig, imm_predict_window  # noqa: E402
from src.utils.io import load_yaml, save_json, set_seed  # noqa: E402


def _load_split(processed_dir: Path, split: str) -> dict[str, np.ndarray]:
    path = processed_dir / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python -m scripts.build_dataset"
        )
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def _eval_imm(
    X: np.ndarray,
    mask: np.ndarray,
    y: np.ndarray,
    *,
    dt: float,
    horizon: int,
    max_samples: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = np.arange(n)
    if n > max_samples:
        idx = rng.choice(n, size=max_samples, replace=False)
    preds = []
    truths = []
    t0 = time.perf_counter()
    cfg = IMMConfig(dt=dt)
    for i in idx:
        # Reconstruct approximate ENU history from body-frame local pos:
        # local_dx/dy/dz are already relative; treat as pseudo-ENU for IMM.
        hist_pos = X[i, :, :3]
        hist_mask = mask[i] > 0.5
        pred = imm_predict_window(
            hist_pos, hist_mask, horizon=horizon, dt=dt, cfg=cfg
        )
        preds.append(pred)
        truths.append(y[i])
    latency = (time.perf_counter() - t0) * 1000.0 / max(len(idx), 1)
    preds_a = np.stack(preds)
    truths_a = np.stack(truths)
    return summarize_forecast(preds_a, truths_a, latency_ms=latency)


def _eval_classical(
    bundle: ClassicalBundle,
    X: np.ndarray,
    mask: np.ndarray,
    y: np.ndarray,
    regime: np.ndarray,
    *,
    max_samples: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = np.arange(n)
    if n > max_samples:
        idx = rng.choice(n, size=max_samples, replace=False)
    Xs, ms, ys, rs = X[idx], mask[idx], y[idx], regime[idx]
    t0 = time.perf_counter()
    pred = bundle.predict_future(Xs, ms)
    regimes = bundle.predict_regime(Xs, ms)
    latency = (time.perf_counter() - t0) * 1000.0 / max(len(idx), 1)
    return summarize_forecast(
        pred, ys, regimes_true=rs, regimes_pred=regimes, latency_ms=latency
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--model-config", type=Path, default=ROOT / "configs" / "model_grid.yaml"
    )
    parser.add_argument(
        "--processed-dir", type=Path, default=ROOT / "data" / "processed"
    )
    parser.add_argument(
        "--artifacts-dir", type=Path, default=ROOT / "artifacts"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["xgboost", "random_forest"],
        choices=["xgboost", "random_forest", "svm", "imm"],
    )
    parser.add_argument("--max-train", type=int, default=12000)
    parser.add_argument("--max-eval", type=int, default=2000)
    parser.add_argument("--skip-imm", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    model_cfg = load_yaml(args.model_config)
    set_seed(int(cfg.get("seed", 42)))
    dt = float(cfg["frames"]["dt"])
    horizon = int(cfg["window"]["horizon"])

    train = _load_split(args.processed_dir, "train")
    test = _load_split(args.processed_dir, "test")
    print(
        f"[data] train={len(train['x'])} test={len(test['x'])} "
        f"L={train['x'].shape[1]} H={train['y'].shape[1]} F={train['x'].shape[2]}"
    )

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {"models": {}}

    # IMM baseline (no training)
    if "imm" in args.models or not args.skip_imm:
        print("[eval] IMM-EKF ...")
        imm_res = _eval_imm(
            test["x"],
            test["mask"],
            test["y"],
            dt=dt,
            horizon=horizon,
            max_samples=args.max_eval,
            seed=int(cfg.get("seed", 42)),
        )
        results["models"]["imm_ekf"] = imm_res
        print(
            f"  IMM  ADE={imm_res['ade_m']:.3f}m  FDE={imm_res['fde_m']:.3f}m  "
            f"lat={imm_res['latency_ms']:.2f}ms"
        )

    classical_cfg = model_cfg.get("classical", {})
    for name in args.models:
        if name == "imm":
            continue
        print(f"[train] {name} ...")
        t0 = time.perf_counter()
        bundle = train_classical(
            name,  # type: ignore[arg-type]
            train["x"],
            train["mask"],
            train["y"],
            train["regime"],
            cfg=classical_cfg,
            dt=dt,
            max_train_samples=args.max_train,
            seed=int(cfg.get("seed", 42)),
        )
        train_s = time.perf_counter() - t0
        out_path = args.artifacts_dir / f"classical_{name}.joblib"
        bundle.save(out_path)
        print(f"  saved {out_path} ({train_s:.1f}s, feats={bundle.feature_dim})")

        ev = _eval_classical(
            bundle,
            test["x"],
            test["mask"],
            test["y"],
            test["regime"],
            max_samples=args.max_eval,
            seed=int(cfg.get("seed", 42)) + 1,
        )
        ev["train_seconds"] = train_s
        results["models"][name] = ev
        print(
            f"  {name} ADE={ev['ade_m']:.3f}m FDE={ev['fde_m']:.3f}m "
            f"regime_acc={ev.get('regime_acc', 0):.3f} lat={ev['latency_ms']:.2f}ms"
        )

    summary_path = args.artifacts_dir / "milestone2_metrics.json"
    save_json(summary_path, results)
    print(f"[done] wrote {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
