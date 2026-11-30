"""Harmonize raw flights, inject maneuvers, simulate radar, and write windows.

If raw downloads are missing, falls back to synthetic flights so the pipeline
is still exercisable offline (tests always use synthetics).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.harmonizer import harmonize_flight  # noqa: E402
from src.data.loaders import (  # noqa: E402
    FlightTrajectory,
    iter_uzh_fpv_dir,
    load_m100_csv,
    load_trajair_txt,
    make_synthetic_flight,
)
from src.data.maneuvers import maybe_augment_maneuver  # noqa: E402
from src.data.radar_sim import radar_config_from_dict, simulate_radar  # noqa: E402
from src.data.window_dataset import (  # noqa: E402
    assert_no_flight_leakage,
    build_windows_for_flight,
    group_split_flight_ids,
    windows_to_arrays,
)
from src.utils.io import load_yaml, save_json, set_seed  # noqa: E402


def _load_raw_flights(raw_dir: Path, cfg: dict) -> list[FlightTrajectory]:
    frames = cfg["frames"]
    origin_lat = float(frames["origin_lat_deg"])
    origin_lon = float(frames["origin_lon_deg"])
    origin_alt = float(frames["origin_alt_m"])
    flights: list[FlightTrajectory] = []

    m100 = raw_dir / "m100" / "flights.csv"
    if m100.exists():
        print(f"[load] M100 {m100}")
        flights.extend(
            load_m100_csv(
                m100,
                origin_lat=origin_lat,
                origin_lon=origin_lon,
                origin_alt=origin_alt,
            )
        )

    uzh_root = raw_dir / "uzh_fpv"
    if uzh_root.exists():
        print(f"[load] UZH-FPV under {uzh_root}")
        for tr in iter_uzh_fpv_dir(uzh_root):
            flights.append(tr)

    trajair_root = raw_dir / "trajair"
    if trajair_root.exists():
        print(f"[load] TrajAir under {trajair_root}")
        # Prefer processed scene files; fall back to any .txt if none found.
        txts = sorted(
            p
            for p in trajair_root.rglob("*.txt")
            if "processed_data" in p.parts
        )
        if not txts:
            txts = sorted(trajair_root.rglob("*.txt"))
        print(f"[load] TrajAir scenes={len(txts)}")
        for txt in txts:
            try:
                flights.extend(load_trajair_txt(txt))
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] skip {txt.name}: {exc}")

    return flights


def _synthetic_corpus(seed: int) -> list[FlightTrajectory]:
    kinds = ["cruise", "hover", "evasive", "dive", "fixedwing"]
    flights = []
    for i, kind in enumerate(kinds * 4):  # 20 synthetic flights
        flights.append(
            make_synthetic_flight(
                f"synth_{kind}_{i}",
                kind=kind,
                duration_s=25.0 + (i % 5),
                dt=0.1,
                seed=seed + i,
            )
        )
    return flights


def build(
    *,
    config_path: Path,
    raw_dir: Path,
    out_dir: Path,
    use_synthetic_if_empty: bool = True,
) -> dict:
    cfg = load_yaml(config_path)
    set_seed(int(cfg.get("seed", 42)))
    rng = np.random.default_rng(int(cfg.get("seed", 42)))

    dt = float(cfg["frames"]["dt"])
    win = cfg["window"]
    splits_cfg = cfg["splits"]
    radar_cfg = radar_config_from_dict(cfg.get("radar", {}))

    flights = _load_raw_flights(raw_dir, cfg)
    if not flights:
        if not use_synthetic_if_empty:
            raise FileNotFoundError(
                f"No raw flights in {raw_dir}. Run scripts.download_datasets first."
            )
        print("[fallback] no raw data — building synthetic corpus")
        flights = _synthetic_corpus(int(cfg.get("seed", 42)))

    print(f"[info] loaded {len(flights)} source flights")

    # Harmonize + optional maneuvers
    processed: list[FlightTrajectory] = []
    for fl in flights:
        try:
            h = harmonize_flight(fl, dt=dt, randomize_yaw=True, rng=rng)
            h = maybe_augment_maneuver(
                h, cfg=cfg.get("maneuvers", {}), rng=rng, dt=dt, p_augment=0.45
            )
            processed.append(h)
        except ValueError as exc:
            print(f"[warn] drop {fl.source_flight_id}: {exc}")

    print(f"[info] processed {len(processed)} flights")

    # Group split by flight id
    mapping = group_split_flight_ids(
        [f.source_flight_id for f in processed],
        train_frac=float(splits_cfg["train_frac"]),
        val_frac=float(splits_cfg["val_frac"]),
        test_frac=float(splits_cfg["test_frac"]),
        seed=int(cfg.get("seed", 42)),
    )

    default_stride = int(win["stride"])
    trajair_stride = int(win.get("trajair_stride", default_stride))
    max_windows = splits_cfg.get("max_windows", {}) or {}

    all_samples = []
    for i, fl in enumerate(processed):
        if (i + 1) % 500 == 0:
            print(f"[windows] {i + 1}/{len(processed)} flights...")
        split = mapping[fl.source_flight_id]
        obs = simulate_radar(fl, cfg=radar_cfg, dt=dt, rng=rng)
        stride = trajair_stride if fl.source == "trajair" else default_stride
        samples = build_windows_for_flight(
            fl,
            obs,
            history_len=int(win["history_len"]),
            horizon=int(win["horizon"]),
            stride=stride,
            dt=dt,
            split=split,
        )
        all_samples.extend(samples)

    leak_report = assert_no_flight_leakage(all_samples)
    print(
        "[split]",
        {k: len(v) for k, v in leak_report.items()},
        f"windows={len(all_samples)}",
    )

    # Cap windows per split for local disk/RAM while preserving flight-ID isolation
    capped: list = []
    for split_name in ("train", "val", "test"):
        subset = [s for s in all_samples if s.split == split_name]
        cap = int(max_windows.get(split_name, 0) or 0)
        if cap > 0 and len(subset) > cap:
            # Sample windows without introducing cross-split flight leakage
            # (subset already single-split). Prefer covering many flights.
            by_flight: dict[str, list] = {}
            for s in subset:
                by_flight.setdefault(s.source_flight_id, []).append(s)
            flight_ids = list(by_flight.keys())
            rng.shuffle(flight_ids)
            picked = []
            # Round-robin one window per flight until cap
            while len(picked) < cap and any(by_flight.values()):
                for fid in flight_ids:
                    if len(picked) >= cap:
                        break
                    bucket = by_flight.get(fid) or []
                    if bucket:
                        picked.append(bucket.pop())
            subset = picked
            print(f"[cap] {split_name}: kept {len(subset)} / cap={cap}")
        capped.extend(subset)

    all_samples = capped
    leak_report = assert_no_flight_leakage(all_samples)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_flights": len(processed),
        "n_windows": len(all_samples),
        "splits": {},
        "leak_check": {k: len(v) for k, v in leak_report.items()},
    }
    for split_name in ("train", "val", "test"):
        subset = [s for s in all_samples if s.split == split_name]
        arrays = windows_to_arrays(subset)
        out_path = out_dir / f"{split_name}.npz"
        np.savez_compressed(
            out_path,
            x=arrays["x"].astype(np.float32),
            y=arrays["y"].astype(np.float32),
            mask=arrays["mask"].astype(np.float32),
            regime=arrays["regime"],
            flight_ids=arrays["flight_ids"],
        )
        summary["splits"][split_name] = {
            "n_windows": int(len(subset)),
            "n_flights": int(len({s.source_flight_id for s in subset})),
            "path": str(out_path),
        }
        print(f"[write] {out_path}  windows={len(subset)}")

    save_json(out_dir / "build_summary.json", summary)
    save_json(out_dir / "flight_split_map.json", mapping)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default.yaml",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=ROOT / "data" / "raw",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "processed",
    )
    parser.add_argument(
        "--require-raw",
        action="store_true",
        help="Fail if raw downloads are missing (no synthetic fallback)",
    )
    args = parser.parse_args(argv)
    build(
        config_path=args.config,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        use_synthetic_if_empty=not args.require_raw,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
