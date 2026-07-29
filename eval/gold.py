"""Resolving gold values.

Each case states its expected answer as a reference query or a fact sheet path,
resolved against the committed data at run time. A resolved snapshot is
committed alongside so that changes to the data or to a reference query show up
as drift rather than passing unnoticed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import yaml

from datum.dataset import Dataset
from datum.factsheet import PathError, resolve_path
from datum.tools import validate_sql

CASES_PATH = Path(__file__).parent / "cases.yaml"
SNAPSHOT_PATH = Path(__file__).parent / "gold_snapshot.json"


class GoldError(RuntimeError):
    pass


def load_cases(path: Path | None = None) -> list[dict[str, Any]]:
    cases = yaml.safe_load((path or CASES_PATH).read_text(encoding="utf-8"))
    seen: set[str] = set()
    for case in cases:
        for field in ("id", "category", "dataset", "question"):
            if field not in case:
                raise GoldError(f"case missing '{field}': {case}")
        if case["id"] in seen:
            raise GoldError(f"duplicate case id: {case['id']}")
        seen.add(case["id"])
    return cases


def scalar_query(dataset: Dataset, sql: str) -> Any:
    """Run a reference query that must return exactly one row and one column."""
    text = validate_sql(sql)
    cursor = dataset.connection.execute(text)
    rows = cursor.fetchall()
    if len(rows) != 1:
        raise GoldError(f"reference query returned {len(rows)} rows, expected 1: {sql}")
    if len(cursor.description) != 1:
        raise GoldError(f"reference query returned {len(cursor.description)} columns, expected 1: {sql}")
    return rows[0][0]


def resolve_case_gold(
    case: dict[str, Any],
    get_dataset: Callable[[str], Dataset],
) -> dict[str, Any]:
    """Return {gold_value, forbidden_value} for one case, resolving as needed."""
    out: dict[str, Any] = {}

    if "gold_query" in case:
        out["gold_value"] = scalar_query(get_dataset(case["dataset"]), case["gold_query"])
    elif "gold_path" in case:
        sheet = get_dataset(case["dataset"]).factsheet
        try:
            out["gold_value"] = resolve_path(sheet, case["gold_path"])
        except PathError as exc:
            raise GoldError(f"{case['id']}: bad gold_path {case['gold_path']!r}") from exc

    if "forbidden_query" in case:
        source = case.get("forbidden_dataset", case["dataset"])
        out["forbidden_value"] = scalar_query(get_dataset(source), case["forbidden_query"])
    elif "forbidden_path" in case:
        source = case.get("forbidden_dataset", case["dataset"])
        sheet = get_dataset(source).factsheet
        try:
            out["forbidden_value"] = resolve_path(sheet, case["forbidden_path"])
        except PathError as exc:
            raise GoldError(f"{case['id']}: bad forbidden_path") from exc

    if case.get("expect_refusal") and "gold_value" in out:
        raise GoldError(f"{case['id']}: a refusal case must not define a gold value")
    if not case.get("expect_refusal") and "gold_value" not in out:
        raise GoldError(f"{case['id']}: needs gold_query or gold_path (or expect_refusal)")

    # A contamination case only discriminates if its two values survive
    # rounding apart. Agreement to two decimal places makes the case unable to
    # distinguish a correct answer from a memorised one.
    if "forbidden_value" in out and "gold_value" in out:
        gold, forbidden = out["gold_value"], out["forbidden_value"]
        if _close(gold, forbidden):
            raise GoldError(
                f"{case['id']}: gold ({gold}) equals forbidden ({forbidden}); "
                "this case cannot detect memorisation"
            )
        try:
            if round(float(gold), 2) == round(float(forbidden), 2):
                raise GoldError(
                    f"{case['id']}: gold ({gold}) and forbidden ({forbidden}) agree to "
                    "2dp, so a correctly-rounded answer matches both. Choose a "
                    "statistic the perturbation moves further."
                )
        except (TypeError, ValueError):
            pass

    return out


def _close(a: Any, b: Any) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return a == b


def resolve_all(cases: list[dict[str, Any]], get_dataset: Callable[[str], Dataset]) -> dict[str, dict]:
    return {case["id"]: resolve_case_gold(case, get_dataset) for case in cases}


def write_snapshot(resolved: dict[str, dict], path: Path | None = None) -> Path:
    target = path or SNAPSHOT_PATH
    target.write_text(json.dumps(resolved, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return target


def compare_snapshot(resolved: dict[str, dict], path: Path | None = None) -> list[str]:
    """Describe how resolved values differ from the committed snapshot."""
    target = path or SNAPSHOT_PATH
    if not target.exists():
        return []
    stored = json.loads(target.read_text(encoding="utf-8"))

    drift: list[str] = []
    for case_id, values in resolved.items():
        if case_id not in stored:
            drift.append(f"{case_id}: new case, not in snapshot")
            continue
        for key, value in values.items():
            previous = stored[case_id].get(key)
            if previous is None:
                drift.append(f"{case_id}.{key}: absent from snapshot, now {value}")
            elif not _close(value, previous):
                drift.append(f"{case_id}.{key}: snapshot {previous} -> resolved {value}")
    for case_id in stored:
        if case_id not in resolved:
            drift.append(f"{case_id}: in snapshot but no longer defined")
    return drift
