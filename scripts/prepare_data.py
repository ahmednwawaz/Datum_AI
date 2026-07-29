"""Fetch and freeze the three pinned datasets, then write a hash manifest.

Run once. The outputs are committed so that gold answers in the eval set stay
pinned to exact bytes; re-running should be a no-op unless a source changes.

    python scripts/prepare_data.py
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datum.profiler import sha256_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

TITANIC_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
NYC311_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv?$limit=25000"

SEED = 42
DROP_FRACTION = 0.20
FARE_NULL_FRACTION = 0.05


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {dest.name} ...", flush=True)
    with urllib.request.urlopen(url, timeout=180) as response:
        dest.write_bytes(response.read())


def build_titanic_variant(source: Path, dest: Path) -> None:
    """Create the contamination-control dataset.

    Rows are dropped, two columns renamed and nulls injected, so that published
    figures for the standard Titanic extract no longer hold for this file.
    """
    frame = pd.read_csv(source)

    frame = frame.sample(frac=1.0 - DROP_FRACTION, random_state=SEED).sort_index()
    frame = frame.rename(columns={"Sex": "Gender", "Pclass": "TicketClass"})

    rng = np.random.default_rng(SEED)
    n_null = int(round(len(frame) * FARE_NULL_FRACTION))
    null_positions = rng.choice(len(frame), size=n_null, replace=False)
    frame.iloc[null_positions, frame.columns.get_loc("Fare")] = np.nan

    frame.to_csv(dest, index=False)


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)

    titanic = RAW / "titanic.csv"
    variant = RAW / "titanic_variant.csv"
    nyc311 = RAW / "nyc311.csv"

    print("Preparing datasets:")
    if not titanic.exists():
        _download(TITANIC_URL, titanic)
    else:
        print("  titanic.csv already present")

    print("  building titanic_variant.csv ...", flush=True)
    build_titanic_variant(titanic, variant)

    if not nyc311.exists():
        _download(NYC311_URL, nyc311)
    else:
        print("  nyc311.csv already present")

    manifest = {}
    for path in (titanic, variant, nyc311):
        frame = pd.read_csv(path, low_memory=False)
        manifest[path.stem] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(path),
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "size_bytes": path.stat().st_size,
        }

    manifest_path = ROOT / "data" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\nManifest:")
    for name, meta in manifest.items():
        size_mb = meta["size_bytes"] / 1_000_000
        print(f"  {name:18s} {meta['rows']:>7,} rows x {meta['columns']:>2} cols  {size_mb:6.2f} MB")
    print(f"\nWrote {manifest_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
