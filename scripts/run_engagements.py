"""Milestone 4: closed-loop interceptor benchmark across guidance × noise.

Examples:
  python -m scripts.run_engagements
  python -m scripts.run_engagements --max-scenarios 40 --predictors cv xgboost
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.guidance.dynamics import InterceptorConfig  # noqa: E402
from src.guidance.engagement import (  # noqa: E402
    EngagementConfig,
    simulate_engagement,
    summarize_engagements,
)
from src.guidance.laws import make_guidance  # noqa: E402
from src.guidance.predictors import make_predictor  # noqa: E402
from src.utils.io import load_yaml, save_json, set_seed  # noqa: E402


def _scenarios_from_synthetic(n: int, seed: int) -> list[np.ndarray]:
    """Build inbound threat paths aimed at the defended origin."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        duration = float(rng.uniform(14.0, 20.0))
        dt = 0.1
        t = np.arange(0.0, duration + 1e-9, dt)
        azimuth = float(rng.uniform(0.0, 2.0 * np.pi))
        elev = float(rng.uniform(0.05, 0.25))
        r0 = float(rng.uniform(420.0, 620.0))
        speed = float(rng.uniform(18.0, 32.0))
        u = np.array(
            [np.cos(azimuth) * np.cos(elev), np.sin(azimuth) * np.cos(elev), np.sin(elev)],
            dtype=np.float64,
        )
        # Start far out; fly toward origin (negative radial)
        start = u * r0
        # Maneuver class
        mode = i % 4
        path = np.zeros((len(t), 3), dtype=np.float64)
        for k, tk in enumerate(t):
            radial = start - u * speed * tk
            if mode == 1:  # weave
                lat = np.array([-u[1], u[0], 0.0])
                ln = np.linalg.norm(lat) + 1e-9
                lat = lat / ln
                radial = radial + lat * 12.0 * np.sin(2.0 * np.pi * tk / 2.5)
            elif mode == 2:  # dive
                radial[2] = max(8.0, radial[2] - 4.0 * tk)
            elif mode == 3:  # pop-up then dive
                radial[2] = radial[2] + 10.0 * np.sin(np.pi * min(tk / duration, 1.0))
            path[k] = radial
        path[:, 2] = np.clip(path[:, 2], 8.0, None)
        out.append(path)
    return out


def _scenarios_from_processed(processed_dir: Path, n: int, seed: int) -> list[np.ndarray]:
    path = processed_dir / "test.npz"
    if not path.exists():
        return []
    data = np.load(path, allow_pickle=True)
    x = data["x"]  # (N, L, F) — positions in first 3
    # Reconstruct a short absolute path from window: use history positions then future y
    y = data["y"]  # displacements from last hist step
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(n, len(x)), replace=False)
    out = []
    for i in idx:
        hist = x[i, :, :3].astype(np.float64)
        last = hist[-1]
        fut = last.reshape(1, 3) + y[i].astype(np.float64)
        path_full = np.concatenate([hist, fut], axis=0)
        # Shift so path approaches origin
        mid = path_full[len(hist) // 2]
        r = np.linalg.norm(mid[:2]) + 1e-6
        scale = 450.0 / r
        shifted = path_full.copy()
        shifted[:, 0] = path_full[:, 0] * scale
        shifted[:, 1] = path_full[:, 1] * scale
        out.append(shifted)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--max-scenarios", type=int, default=60)
    parser.add_argument(
        "--guidance",
        nargs="+",
        default=["pure_pursuit", "apn", "predictive_lead"],
    )
    parser.add_argument(
        "--predictors",
        nargs="+",
        default=["cv", "ca", "xgboost"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--from-processed",
        action="store_true",
        help="Use short test-window paths (debug). Default: inbound synthetic threats.",
    )
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    set_seed(args.seed)
    icfg = cfg.get("interceptor", {})
    base_eng = EngagementConfig(
        kill_radius_m=float(icfg.get("kill_radius_m", 3.5)),
        launch_range_m=float(icfg.get("launch_range_m", 600.0)),
        protected_dome_m=float(icfg.get("protected_dome_m", 50.0)),
        max_flight_time_s=float(icfg.get("max_flight_time_s", 25.0)),
        interceptor=InterceptorConfig(
            v_max_mps=float(icfg.get("v_max_mps", 55.0)),
            a_max_g=float(icfg.get("a_max_g", 6.0)),
            actuator_tau_s=float(icfg.get("actuator_tau_s", 0.12)),
            physics_dt=float(icfg.get("physics_dt", 0.05)),
        ),
    )

    if args.from_processed:
        scenarios = _scenarios_from_processed(args.processed_dir, args.max_scenarios, args.seed)
        if not scenarios:
            scenarios = _scenarios_from_synthetic(args.max_scenarios, args.seed)
    else:
        scenarios = _scenarios_from_synthetic(args.max_scenarios, args.seed)
    print(f"[m4] scenarios={len(scenarios)} source={'processed' if args.from_processed else 'synthetic_inbound'}")

    noise_grid = [
        {"name": "clean", "pos_noise_sigma_m": 0.0, "vel_noise_sigma_mps": 0.0, "dropout_prob": 0.0},
        {"name": "mild", "pos_noise_sigma_m": 2.5, "vel_noise_sigma_mps": 0.5, "dropout_prob": 0.05},
        {"name": "harsh", "pos_noise_sigma_m": 6.0, "vel_noise_sigma_mps": 1.5, "dropout_prob": 0.15},
    ]

    results: dict = {"scenarios": len(scenarios), "grid": {}}
    for gname in args.guidance:
        for pname in args.predictors:
            # Predictive lead benefits from a predictor; PP/APN still accept one for APN augment
            guidance = make_guidance(
                gname,
                v_cmd=base_eng.interceptor.v_max_mps,
                v_int=base_eng.interceptor.v_max_mps,
            )
            predictor = make_predictor(
                pname,
                horizon=20,
                dt=float(cfg.get("frames", {}).get("dt", 0.1)),
                artifacts_dir=args.artifacts_dir,
            )
            for noise in noise_grid:
                key = f"{gname}|{pname}|{noise['name']}"
                eng_cfg = EngagementConfig(
                    kill_radius_m=base_eng.kill_radius_m,
                    launch_range_m=base_eng.launch_range_m,
                    protected_dome_m=base_eng.protected_dome_m,
                    max_flight_time_s=base_eng.max_flight_time_s,
                    interceptor=base_eng.interceptor,
                    pos_noise_sigma_m=float(noise["pos_noise_sigma_m"]),
                    vel_noise_sigma_mps=float(noise["vel_noise_sigma_mps"]),
                    dropout_prob=float(noise["dropout_prob"]),
                )
                runs = []
                for i, path in enumerate(scenarios):
                    runs.append(
                        simulate_engagement(
                            path,
                            guidance=guidance,
                            predictor=predictor,
                            cfg=eng_cfg,
                            target_dt=float(cfg.get("frames", {}).get("dt", 0.1)),
                            seed=args.seed + i,
                        )
                    )
                summary = summarize_engagements(runs, eng_cfg.kill_radius_m)
                results["grid"][key] = summary
                print(
                    f"  {key}: hit={summary['hit_rate']:.3f} "
                    f"miss={summary['mean_miss_m']:.2f}m "
                    f"med={summary['median_miss_m']:.2f}m"
                )

    out = args.artifacts_dir / "milestone4_metrics.json"
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    save_json(out, results)
    print(f"[done] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
