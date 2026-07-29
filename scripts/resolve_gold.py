"""Resolve every gold value and write the committed snapshot.

Run after changing cases.yaml or the data. Uses no API calls — this is the
cheap way to prove the eval set is well-formed before spending tokens on it.

    python scripts/resolve_gold.py [--write]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datum.cache import CacheLayer  # noqa: E402
from datum.config import load_settings  # noqa: E402
from datum.dataset import load_dataset  # noqa: E402
from datum.logging_setup import new_run_id, setup_logging  # noqa: E402
from eval.gold import compare_snapshot, load_cases, resolve_all, write_snapshot  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="update gold_snapshot.json")
    args = parser.parse_args()

    setup_logging("WARNING")
    new_run_id()
    settings = load_settings(require_api_key=False)
    profile_cache = CacheLayer(settings.cache_dir, "profile")

    loaded: dict = {}

    def get_dataset(name: str):
        if name not in loaded:
            loaded[name] = load_dataset(name, profile_cache)
        return loaded[name]

    cases = load_cases()
    resolved = resolve_all(cases, get_dataset)

    by_category: dict[str, int] = {}
    print(f"{'case':10s} {'category':16s} {'gold':>22s}   forbidden")
    print("-" * 72)
    for case in cases:
        values = resolved[case["id"]]
        by_category[case["category"]] = by_category.get(case["category"], 0) + 1
        gold = values.get("gold_value", "(refusal)")
        forbidden = values.get("forbidden_value", "")
        gold_text = f"{gold:.6f}" if isinstance(gold, float) else str(gold)
        forbidden_text = f"{forbidden:.6f}" if isinstance(forbidden, float) else str(forbidden)
        print(f"{case['id']:10s} {case['category']:16s} {gold_text:>22s}   {forbidden_text}")

    print("-" * 72)
    print("cases by category:", ", ".join(f"{k}={v}" for k, v in sorted(by_category.items())))
    print("total:", len(cases))

    drift = compare_snapshot(resolved)
    if drift:
        print("\nDRIFT vs committed snapshot:")
        for line in drift:
            print("  -", line)

    if args.write:
        path = write_snapshot(resolved)
        print(f"\nwrote {path.name}")
    elif drift:
        print("\nRe-run with --write to accept these values.")
        return 1

    for dataset in loaded.values():
        dataset.close()
    profile_cache.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
