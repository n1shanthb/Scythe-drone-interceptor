"""Download real-world flight datasets used as kinematic proxies.

Expected download size (defaults):
- CMU DJI M100 flights.csv: ~107 MB
- UZH-FPV raw Leica GT zips: ~1–2 MB total
- TrajAir 7days1 processed zip: ~38 MB (use --trajair-full for ~315 MB)

Unit tests do NOT call this script.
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

UZH_RAW_BASE = "http://rpg.ifi.uzh.ch/datasets/uzh-fpv-newer-versions/raw"
UZH_SEQUENCES = [
    "indoor_forward_3",
    "indoor_forward_5",
    "indoor_forward_6",
    "indoor_forward_7",
    "indoor_forward_9",
    "indoor_forward_10",
    "indoor_45_2",
    "indoor_45_4",
    "indoor_45_9",
    "outdoor_forward_1",
    "outdoor_forward_3",
    "outdoor_forward_5",
    "outdoor_45_1",
]

# Figshare file IDs for TrajAir (article 14866251)
TRAJAIR_7DAYS1 = {
    "url": "https://ndownloader.figshare.com/files/28625121",
    "filename": "trajair/7days1.zip",
    "approx_mb": 38,
}
TRAJAIR_FULL = {
    "url": "https://ndownloader.figshare.com/files/28625106",
    "filename": "trajair/111_days.zip",
    "approx_mb": 315,
}

DATASETS = {
    "m100": {
        "url": "https://ndownloader.figshare.com/files/26385151",
        "filename": "m100/flights.csv",
        "approx_mb": 107,
        "description": "CMU DJI Matrice 100 flights.csv",
    },
    "trajair": {
        **TRAJAIR_7DAYS1,
        "description": "CMU TrajAir 7days1 processed trajectories",
        "unzip": True,
    },
    "uzh_fpv": {
        "manifest": [
            {
                "url": f"{UZH_RAW_BASE}/{name}.zip",
                "filename": f"uzh_fpv/{name}.zip",
                "approx_mb": 0.1,
                "unzip": True,
            }
            for name in UZH_SEQUENCES
        ],
        "description": "UZH-FPV raw Leica prism trajectories (text only)",
        "approx_mb": 2,
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(
    url: str,
    dest: Path,
    *,
    timeout: int = 180,
    min_bytes: int = 1024,
    retries: int = 4,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[skip] exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    if dest.exists() and dest.stat().st_size < min_bytes:
        print(f"[retry] removing empty/partial file: {dest}")
        dest.unlink()

    headers = {"User-Agent": "drone-intercept/0.1 (research; local download)"}
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        print(f"[get] {url} (attempt {attempt}/{retries})")
        print(f"  -> {dest}")
        tmp = dest.with_suffix(dest.suffix + ".partial")
        try:
            with requests.get(
                url, stream=True, timeout=timeout, allow_redirects=True, headers=headers
            ) as r:
                r.raise_for_status()
                ctype = (r.headers.get("content-type") or "").lower()
                total = int(r.headers.get("content-length") or 0)
                if total == 0 and "text/html" in ctype:
                    raise RuntimeError(
                        f"Server returned empty/HTML response for {url}. "
                        "Try the figshare direct file URL or re-run later."
                    )
                written = 0
                with tmp.open("wb") as f, tqdm(
                    total=total if total > 0 else None,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name,
                ) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
                            bar.update(len(chunk))
            if written < min_bytes:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"Downloaded only {written} bytes from {url}")
            tmp.replace(dest)
            print(
                f"  sha256={_sha256(dest)[:16]}...  size={dest.stat().st_size / 1e6:.1f} MB"
            )
            return dest
        except (
            requests.RequestException,
            RuntimeError,
            OSError,
        ) as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            print(f"[warn] download failed attempt {attempt}: {exc}")
    assert last_err is not None
    raise last_err


def maybe_unzip(path: Path, dest_dir: Path | None = None) -> None:
    if not zipfile.is_zipfile(path):
        print(f"[warn] not a zip, skip unzip: {path}")
        return
    dest_dir = dest_dir or path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[unzip] {path.name} -> {dest_dir}")
    with zipfile.ZipFile(path, "r") as zf:
        zf.extractall(dest_dir)


def estimate_total_mb(names: list[str], *, trajair_full: bool = False) -> float:
    total = 0.0
    for name in names:
        if name == "trajair" and trajair_full:
            total += float(TRAJAIR_FULL["approx_mb"])
        else:
            total += float(DATASETS[name].get("approx_mb", 0))
    return total


def download_dataset(name: str, raw_dir: Path, *, trajair_full: bool = False) -> None:
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name}. Choose from {list(DATASETS)}")
    meta = dict(DATASETS[name])
    if name == "trajair" and trajair_full:
        meta.update(TRAJAIR_FULL)
        meta["description"] = "CMU TrajAir 111_days full processed trajectories"
        meta["unzip"] = True

    print(f"\n=== {name}: {meta['description']} (~{meta.get('approx_mb', '?')} MB) ===")

    if "manifest" in meta:
        ok = 0
        for item in meta["manifest"]:
            dest = raw_dir / item["filename"]
            try:
                download_file(item["url"], dest, min_bytes=100)
                if item.get("unzip"):
                    maybe_unzip(dest, dest.parent / dest.stem)
                ok += 1
            except (requests.HTTPError, RuntimeError, OSError) as exc:
                print(f"[warn] failed {item['url']}: {exc}")
        print(f"[info] uzh_fpv downloaded {ok}/{len(meta['manifest'])} sequences")
        return

    dest = raw_dir / meta["filename"]
    download_file(meta["url"], dest, min_bytes=10_000)
    if meta.get("unzip"):
        maybe_unzip(dest, dest.parent / Path(meta["filename"]).stem)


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
        "--trajair-full",
        action="store_true",
        help="Download full TrajAir 111_days.zip (~315 MB) instead of 7days1 (~38 MB)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print planned downloads and sizes",
    )
    args = parser.parse_args(argv)

    total = estimate_total_mb(args.datasets, trajair_full=args.trajair_full)
    print(f"Planned download ~ {total:.0f} MB -> {args.raw_dir}")
    if args.dry_run:
        for name in args.datasets:
            print(f"  - {name}: {DATASETS[name]['description']}")
        return 0

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        download_dataset(name, args.raw_dir, trajair_full=args.trajair_full)
    print("\nDone. Next: python -m scripts.build_dataset")
    return 0


if __name__ == "__main__":
    sys.exit(main())
