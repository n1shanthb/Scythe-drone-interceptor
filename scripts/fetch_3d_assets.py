"""Download verified free GLB models into frontend/public/models (E: drive).

Sources (raw GitHub — CC0 / Apache-2.0):
  - praxis-cornell quadcopter_drone.glb
  - CesiumGS CesiumDrone.glb + GroundVehicle.glb
  - zuujis-cc0 f35.glb (fixed-wing threat silhouette)
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "frontend" / "public" / "models"

ASSETS = [
    {
        "name": "quadcopter_drone.glb",
        "url": "https://raw.githubusercontent.com/praxis-cornell/cs5757-public-sp26/main/lectures/assets/quadcopter_drone.glb",
        "license": "course asset / educational",
    },
    {
        "name": "cesium_drone.glb",
        "url": "https://raw.githubusercontent.com/CesiumGS/cesium/main/Apps/SampleData/models/CesiumDrone/CesiumDrone.glb",
        "license": "Apache-2.0 (CesiumGS)",
    },
    {
        "name": "fixedwing_threat.glb",
        "url": "https://raw.githubusercontent.com/zuujis-cc0/free-game-assets-aircraft/main/models/f35/f35.glb",
        "license": "CC0 1.0 (zuujis-cc0)",
    },
    {
        "name": "ground_vehicle.glb",
        "url": "https://raw.githubusercontent.com/CesiumGS/cesium/main/Apps/SampleData/models/GroundVehicle/GroundVehicle.glb",
        "license": "Apache-2.0 (CesiumGS)",
    },
]


def _sha16(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:16]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    credits: list[str] = ["# 3D model credits\n"]
    for asset in ASSETS:
        dest = OUT / asset["name"]
        print(f"Fetching {asset['name']} ...")
        req = urllib.request.Request(
            asset["url"],
            headers={"User-Agent": "DroneInterceptAssetFetcher/1.0"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        if data[:4] != b"glTF":
            print(f"ERROR: {asset['name']} is not a GLB (got {data[:16]!r})", file=sys.stderr)
            return 1
        dest.write_bytes(data)
        print(f"  wrote {dest} ({len(data):,} bytes, sha1={_sha16(data)})")
        credits.append(f"- `{asset['name']}` — {asset['license']}\n  {asset['url']}\n")
    (OUT / "CREDITS.md").write_text("".join(credits), encoding="utf-8")
    print(f"Done. Assets in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
