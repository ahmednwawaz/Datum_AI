"""Deterministic dataset profiler.

Produces the fact sheet used both to ground the agent and to verify its claims.
No model is involved: the output must be reproducible from the file alone.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
from pandas.api import types as ptypes

from .factsheet import (
    PROFILER_VERSION,
    CategoryCount,
    ColumnProfile,
    FactSheet,
    NumericStats,
    clean_float,
)

TOP_K = 10

# PII classification runs in three tiers. See ARCHITECTURE.md for why a single
# substring match is not sufficient.

# Tier 1: personal identifiers, flagged whatever their cardinality.
_PII_ALWAYS = re.compile(r"ssn|passport|e-?mail|phone|dob|birth", re.IGNORECASE)

# Tier 2: context-dependent tokens, flagged only when the column is also
# non-numeric and high-cardinality.
_PII_IF_IDENTIFYING = re.compile(
    r"name|address|addr|street|zip|postcode|passenger|ticket|cabin|"
    r"resident|contact|descriptor|complaint",
    re.IGNORECASE,
)

# Tier 3: coordinates, which identify a location despite being numeric.
_PII_GEO = re.compile(r"latitude|longitude|(^|_)lat($|_)|(^|_)lon(g)?($|_)", re.IGNORECASE)

_IDENTIFYING_MIN_DISTINCT = 25
_IDENTIFYING_MIN_RATIO = 0.05
_HIGH_CARDINALITY_RATIO = 0.9


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _column_kind(series: pd.Series) -> str:
    if ptypes.is_bool_dtype(series):
        return "boolean"
    if ptypes.is_numeric_dtype(series):
        return "numeric"
    if ptypes.is_datetime64_any_dtype(series):
        return "datetime"
    if ptypes.is_string_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical"
    return "other"


def _classify_pii(name: str, kind: str, distinct_count: int, row_count: int) -> tuple[bool, str | None]:
    """Decide whether a column may hold personal data.

    Returns the flag and a reason, so a withheld column can be explained rather
    than silently disappearing.
    """
    ratio = distinct_count / row_count if row_count else 0.0

    if _PII_ALWAYS.search(name):
        return True, "column name denotes a personal identifier"

    if _PII_GEO.search(name):
        return True, "geographic coordinates can identify an individual location"

    if kind in ("categorical", "other"):
        if ratio >= _HIGH_CARDINALITY_RATIO:
            return True, "near-unique text column (identifier or free text)"
        if (
            _PII_IF_IDENTIFYING.search(name)
            and distinct_count >= _IDENTIFYING_MIN_DISTINCT
            and ratio >= _IDENTIFYING_MIN_RATIO
        ):
            return True, "personal-data name pattern with identifying cardinality"

    return False, None


def _numeric_stats(series: pd.Series) -> NumericStats:
    values = series.dropna()
    if values.empty:
        return NumericStats()

    q1 = clean_float(values.quantile(0.25))
    q3 = clean_float(values.quantile(0.75))

    outliers = None
    if q1 is not None and q3 is not None:
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = int(((values < low) | (values > high)).sum())

    return NumericStats(
        min=clean_float(values.min()),
        max=clean_float(values.max()),
        mean=clean_float(values.mean()),
        median=clean_float(values.median()),
        std=clean_float(values.std()),
        q1=q1,
        q3=q3,
        outlier_count=outliers,
    )


def _top_k(series: pd.Series) -> list[CategoryCount]:
    counts = series.dropna().value_counts().head(TOP_K)
    return [CategoryCount(value=str(idx), count=int(n)) for idx, n in counts.items()]


def _correlations(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    numeric = frame.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return {}
    matrix = numeric.corr(numeric_only=True)
    out: dict[str, dict[str, float]] = {}
    for col_a in matrix.columns:
        row: dict[str, float] = {}
        for col_b in matrix.columns:
            value = clean_float(matrix.at[col_a, col_b])
            if value is not None:
                row[str(col_b)] = round(value, 6)
        out[str(col_a)] = row
    return out


def profile_frame(frame: pd.DataFrame, *, source_sha256: str, source_name: str) -> FactSheet:
    """Build a fact sheet from an in-memory frame."""
    row_count = int(len(frame))
    columns: dict[str, ColumnProfile] = {}

    for name in frame.columns:
        series = frame[name]
        kind = _column_kind(series)
        null_count = int(series.isna().sum())
        distinct_count = int(series.nunique(dropna=True))
        is_pii, pii_reason = _classify_pii(str(name), kind, distinct_count, row_count)

        columns[str(name)] = ColumnProfile(
            name=str(name),
            dtype=str(series.dtype),
            kind=kind,
            null_count=null_count,
            null_rate=round(null_count / row_count, 6) if row_count else 0.0,
            distinct_count=distinct_count,
            is_candidate_pii=is_pii,
            pii_reason=pii_reason,
            numeric=_numeric_stats(series) if kind == "numeric" else None,
            # Sample values are withheld for candidate-PII columns.
            top_k=None if is_pii else (_top_k(series) if kind in ("categorical", "boolean") else None),
        )

    return FactSheet(
        profiler_version=PROFILER_VERSION,
        source_sha256=source_sha256,
        source_name=source_name,
        row_count=row_count,
        column_count=int(frame.shape[1]),
        columns=columns,
        correlations=_correlations(frame),
    )


def profile_csv(path: str | Path) -> FactSheet:
    """Read a CSV and profile it. The hash is of the file bytes, not the frame."""
    path = Path(path)
    frame = pd.read_csv(path)
    return profile_frame(frame, source_sha256=sha256_file(path), source_name=path.name)
