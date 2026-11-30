"""Download real-world flight datasets used as kinematic proxies.

Total expected download size: ~500–550 MB (CSV / text trajectories only).
Unit tests do NOT call this script.

Sources
-------
- CMU DJI Matrice 100 (Rodrigues et al.): ~90–150 MB CSV
- UZH-FPV public ground-truth text files: ~5–20 MB
- CMU TrajAir processed trajectories: ~400 MB zip
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "data" / "raw"

# Primary URLs (may redirect). Checksums are optional soft checks.
DATASETS = {
    "m100": {
        "url": "https://ndownloader.figshare.com/files/26385151",
        "filename": "m100/flights.csv",
        "approx_mb": 90,
        "description": "CMU DJI Matrice 100 flights.csv",
    },
    "trajair": {
        "url": "https://kilthub.cmu.edu/ndownloader/articles/14866251/versions/1",
        "filename": "trajair/trajair.zip",
        "approx_mb": 400,
        "description": "CMU TrajAir terminal ADS-B trajectories zip",
        "unzip": True,
    },
    "uzh_fpv": {
        # Manifest of small public GT text URLs (Leica / groundtruth).
        # Full image/event bags are intentionally NOT downloaded.
        "manifest": [
            {
                "url": "https://rpg.ifi.uzh.ch/datasets/uzh-fpv/ground_truths/indoor_forward_3_snapdragon_with_gt.zip",
                "filename": "uzh_fpv/indoor_forward_3_snapdragon_with_gt.zip",
                "approx_mb": 2,
                "unzip": True,
            },
            {
                "url": "https://rpg.ifi.uzh.ch/datasets/uzh-fpv/ground_truths/indoor_forward_5_snapdragon_with_gt.zip",
                "filename": "uzh_fpv/indoor_forward_5_snapdragon_with_gt.zip",
                "approx_mb": 2,
                "unzip": True,
            },
            {
                "url": "https://rpg.ifi.uzh.ch/datasets/uzh-fpv/ground_truths/indoor_forward_6_snapdragon_with_gt.zip",
                "filename": "uzh_fpv/indoor_forward_6_snapdragon_with_gt.zip",
                "approx_mb": 2,
                "unzip": True,
            },
            {
                "url": "https://rpg.ifi.uzh.ch/datasets/uzh-fpv/ground_truths/indoor_forward_7_snapdragon_with_gt.zip",
                "filename": "uzh_fpv/indoor_forward_7_snapdragon_with_gt.zip",
                "approx_mb": 2,
                "unzip": True,
            },
            {
                "url": "https://rpg.ifi.uzh.ch/datasets/uzh-fpv/ground_truths/outdoor_forward_1_snapdragon_with_gt.zip",
                "filename": "uzh_fpv/outdoor_forward_1_snapdragon_with_gt.zip",
                "approx_mb": 2,
                "unzip": True,
            },
            {
                "url": "https://rpg.ifi.uzh.ch/datasets/uzh-fpv/ground_truths/outdoor_forward_3_snapdragon_with_gt.zip",
                "filename": "uzh_fpv/outdoor_forward_3_snapdragon_with_gt.zip",
                "approx_mb": 2,
                "unzip": True,
            },
            {
                "url": "https://rpg.ifi.uzh.ch/datasets/uzh-fpv/ground_truths/outdoor_forward_5_snapdragon_with_gt.zip",
                "filename": "uzh_fpv/outdoor_forward_5_snapdragon_with_gt.zip",
                "approx_mb": 2,
                "unzip": True,
            },
        ],
        "description": "UZH-FPV public ground-truth zips (text poses only)",
        "approx_mb": 15,
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, *, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] exists: {dest}")
        return dest

    print(f"[get] {url}")
    print(f"  -> {dest}")
    with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        with tmp.open("wb") as f, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            desc=dest.name,
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
        tmp.replace(dest)
    print(f"  sha256={_sha256(dest)[:16]}…  size={dest.stat().st_size / 1e6:.1f} MB")
    return dest


def maybe_unzip(path: Path, dest_dir: Path | None = None) -> None:
    if not zipfile.is_zipfile(path):
        return
    dest_dir = dest_dir or path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[unzip] {path.name} -> {dest_dir}")
    with zipfile.ZipFile(path, "r") as zf:
        zf.extractall(dest_dir)


def estimate_total_mb(names: list[str]) -> float:
    total = 0.0
    for name in names:
        meta = DATASETS[name]
        total += float(meta.get("approx_mb", 0))
    return total


def download_dataset(name: str, raw_dir: Path) -> None:
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name}. Choose from {list(DATASETS)}")
    meta = DATASETS[name]
    print(f"\n=== {name}: {meta['description']} (~{meta.get('approx_mb', '?')} MB) ===")

    if "manifest" in meta:
        for item in meta["manifest"]:
            dest = raw_dir / item["filename"]
            try:
                download_file(item["url"], dest)
                if item.get("unzip"):
                    maybe_unzip(dest, dest.parent / dest.stem)
            except requests.HTTPError as exc:
                print(f"[warn] failed {item['url']}: {exc}")
        return

    dest = raw_dir / meta["filename"]
    download_file(meta["url"], dest)
    if meta.get("unzip"):
        maybe_unzip(dest, dest.parent / "extracted")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["m100", "uzh_fpv", "trajair"],
        choices=list(DATASETS),
        help="Which datasets to download",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW,
        help="Destination root for raw downloads",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print planned downloads and sizes",
    )
    args = parser.parse_args(argv)

    total = estimate_total_mb(args.datasets)
    print(f"Planned download ≈ {total:.0f} MB -> {args.raw_dir}")
    if args.dry_run:
        for name in args.datasets:
            print(f"  - {name}: {DATASETS[name]['description']}")
        return 0

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        download_dataset(name, args.raw_dir)
    print("\nDone. Next: python -m scripts.build_dataset")
    return 0


if __name__ == "__main__":
    sys.exit(main())
