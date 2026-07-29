"""Fact sheet schema and path resolution.

A fact sheet is the profiler's output: a JSON-serialisable statistical summary
of one dataset. Every leaf is reachable by a dotted path such as
``columns.Age.null_rate``, so a claim can cite a specific statistic and be
checked against it.
"""

from __future__ import annotations

import math
import re
from typing import Any

from pydantic import BaseModel, Field

# Forms part of the profile cache key. Bump whenever profiler output changes
# meaning, or cached fact sheets from the previous version will still be served.
PROFILER_VERSION = "1.0.0"


class NumericStats(BaseModel):
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    q1: float | None = None
    q3: float | None = None
    outlier_count: int | None = None


class CategoryCount(BaseModel):
    value: str
    count: int


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    kind: str  # numeric | categorical | datetime | boolean | other
    null_count: int
    null_rate: float
    distinct_count: int
    is_candidate_pii: bool = False
    numeric: NumericStats | None = None
    top_k: list[CategoryCount] | None = None  # withheld when is_candidate_pii
    pii_reason: str | None = None


class FactSheet(BaseModel):
    profiler_version: str = PROFILER_VERSION
    source_sha256: str
    source_name: str
    row_count: int
    column_count: int
    columns: dict[str, ColumnProfile] = Field(default_factory=dict)
    # correlations[a][b] -> pearson r, numeric columns only
    correlations: dict[str, dict[str, float]] = Field(default_factory=dict)

    @property
    def pii_columns(self) -> list[str]:
        return [c.name for c in self.columns.values() if c.is_candidate_pii]


class PathError(KeyError):
    """Raised when a dotted path does not resolve against a fact sheet."""


def resolve_path(sheet: FactSheet, path: str) -> Any:
    """Resolve a dotted fact sheet path to a scalar.

    Supported shapes::

        row_count
        column_count
        columns.<column>.<field>
        columns.<column>.numeric.<field>
        columns.<column>.top_k[<index>].<value|count>
        correlations.<column_a>.<column_b>

    Column names may themselves contain dots, so the column segment is
    recovered by splitting from the right rather than the left.
    """
    if not path:
        raise PathError("empty path")

    parts = path.split(".", 1)
    head = parts[0]

    if head == "columns":
        if len(parts) < 2:
            raise PathError(path)
        return _resolve_column(sheet, parts[1], path)

    if head == "correlations":
        if len(parts) < 2:
            raise PathError(path)
        col_a, _, col_b = parts[1].rpartition(".")
        if not col_a or not col_b:
            raise PathError(path)
        try:
            return sheet.correlations[col_a][col_b]
        except KeyError as exc:
            raise PathError(path) from exc

    if "." in path:
        raise PathError(path)
    if not hasattr(sheet, head) or head not in FactSheet.model_fields:
        raise PathError(path)
    return getattr(sheet, head)


# Both `top_k[0]` and `top_k.0` are accepted. Models use either, and rejecting
# one would report a valid citation as fabricated.
_TOP_K_INDEX = re.compile(r"\.top_k(?:\[(\d+)\]|\.(\d+))$")


def _resolve_column(sheet: FactSheet, remainder: str, full_path: str) -> Any:
    name, _, field = remainder.rpartition(".")
    if not name:
        raise PathError(full_path)

    # Peel off a nested block: `columns.Age.numeric.mean` or
    # `columns.Embarked.top_k[1].count`.
    nested: str | None = None
    index: int | None = None
    if name.endswith(".numeric"):
        name, nested = name[: -len(".numeric")], "numeric"
    else:
        match = _TOP_K_INDEX.search(name)
        if match:
            nested = "top_k"
            index = int(match.group(1) or match.group(2))
            name = name[: match.start()]

    column = sheet.columns.get(name)
    if column is None:
        raise PathError(full_path)

    target: BaseModel = column
    if nested == "numeric":
        if column.numeric is None:
            raise PathError(full_path)
        target = column.numeric
    elif nested == "top_k":
        # None for candidate-PII columns, whose sample values are withheld.
        if column.top_k is None or index is None or not (0 <= index < len(column.top_k)):
            raise PathError(full_path)
        target = column.top_k[index]

    if field not in type(target).model_fields:
        raise PathError(full_path)
    return getattr(target, field)


def clean_float(value: Any) -> float | None:
    """Coerce a pandas scalar to a JSON-safe float, mapping NaN/inf to None."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out
