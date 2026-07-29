"""Profiler tests anchored on published facts about the Titanic extract.

The expected values below are properties of the Kaggle training split that can
be checked against any independent description of it. They are not read back
from this project's own output, so a profiler bug cannot make them pass.
"""

from __future__ import annotations

import pytest

from datum.factsheet import PathError, resolve_path

# Kaggle Titanic training split, 891 rows.
KNOWN_ROWS = 891
KNOWN_SURVIVORS = 342
KNOWN_MALE = 577
KNOWN_FEMALE = 314
KNOWN_AGE_NULLS = 177
KNOWN_CABIN_NULLS = 687
KNOWN_EMBARKED_NULLS = 2
KNOWN_MAX_FARE = 512.3292


def test_shape_matches_published_dataset(titanic):
    assert titanic.factsheet.row_count == KNOWN_ROWS
    assert titanic.factsheet.column_count == 12


def test_null_counts_match_published_dataset(titanic):
    columns = titanic.factsheet.columns
    assert columns["Age"].null_count == KNOWN_AGE_NULLS
    assert columns["Cabin"].null_count == KNOWN_CABIN_NULLS
    assert columns["Embarked"].null_count == KNOWN_EMBARKED_NULLS
    assert columns["Survived"].null_count == 0


def test_numeric_summary_matches_published_dataset(titanic):
    fare = titanic.factsheet.columns["Fare"].numeric
    assert fare is not None
    assert fare.max == pytest.approx(KNOWN_MAX_FARE)
    assert fare.min == pytest.approx(0.0)

    age = titanic.factsheet.columns["Age"].numeric
    assert age is not None
    assert age.max == pytest.approx(80.0)


def test_sql_view_agrees_with_published_counts(titanic):
    """The SQL surface and the published dataset must describe the same rows."""
    cursor = titanic.connection.execute(
        "SELECT SUM(Survived), COUNT(*), "
        "SUM(CASE WHEN Sex='male' THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN Sex='female' THEN 1 ELSE 0 END) FROM data"
    )
    survivors, rows, male, female = cursor.fetchone()
    assert (survivors, rows, male, female) == (
        KNOWN_SURVIVORS, KNOWN_ROWS, KNOWN_MALE, KNOWN_FEMALE,
    )


def test_null_rate_is_consistent_with_null_count(titanic):
    for column in titanic.factsheet.columns.values():
        expected = column.null_count / titanic.factsheet.row_count
        assert column.null_rate == pytest.approx(expected, abs=1e-6)


def test_correlation_matrix_is_symmetric_with_unit_diagonal(titanic):
    correlations = titanic.factsheet.correlations
    assert correlations, "numeric columns should produce a correlation matrix"
    for a, row in correlations.items():
        assert row[a] == pytest.approx(1.0)
        for b, value in row.items():
            assert value == pytest.approx(correlations[b][a])
            assert -1.0 <= value <= 1.0


def test_variant_differs_from_canonical_as_the_perturbation_intends(titanic, variant):
    """The contamination control is only useful if it actually differs."""
    assert variant.factsheet.row_count < titanic.factsheet.row_count
    assert variant.factsheet.row_count == pytest.approx(KNOWN_ROWS * 0.8, abs=1)

    assert "Gender" in variant.factsheet.columns
    assert "Sex" not in variant.factsheet.columns
    assert "TicketClass" in variant.factsheet.columns
    assert "Pclass" not in variant.factsheet.columns

    # Fare nulls were injected; the canonical extract has none.
    assert titanic.factsheet.columns["Fare"].null_count == 0
    assert variant.factsheet.columns["Fare"].null_count > 0


def test_perturbation_is_deterministic(profile_cache):
    """Re-running prepare_data must not move the gold values."""
    from datum.profiler import sha256_file
    from scripts.prepare_data import build_titanic_variant  # noqa: PLC0415
    import tempfile
    from pathlib import Path

    from datum.dataset import RAW_DIR

    with tempfile.TemporaryDirectory() as tmp:
        rebuilt = Path(tmp) / "variant.csv"
        build_titanic_variant(RAW_DIR / "titanic.csv", rebuilt)
        assert sha256_file(rebuilt) == sha256_file(RAW_DIR / "titanic_variant.csv")


# --- path resolution --------------------------------------------------------


def test_paths_resolve_to_the_same_values_the_profile_holds(titanic):
    sheet = titanic.factsheet
    assert resolve_path(sheet, "row_count") == sheet.row_count
    assert resolve_path(sheet, "columns.Age.null_count") == sheet.columns["Age"].null_count
    assert resolve_path(sheet, "columns.Age.numeric.mean") == sheet.columns["Age"].numeric.mean
    assert resolve_path(sheet, "correlations.Age.Fare") == sheet.correlations["Age"]["Fare"]


def test_top_k_entries_are_citable_by_index(titanic):
    """Categorical frequencies are real ground truth, so a claim must be able
    to cite a specific entry rather than the whole list."""
    sheet = titanic.factsheet
    top = sheet.columns["Sex"].top_k
    assert top is not None

    assert resolve_path(sheet, "columns.Sex.top_k[0].value") == top[0].value
    assert resolve_path(sheet, "columns.Sex.top_k[0].count") == top[0].count
    assert resolve_path(sheet, "columns.Sex.top_k[1].count") == top[1].count
    # Dot-indexed form, which models use interchangeably with brackets.
    assert resolve_path(sheet, "columns.Sex.top_k.0.count") == top[0].count
    assert resolve_path(sheet, "columns.Sex.top_k.1.value") == top[1].value
    # Titanic has 577 male and 314 female passengers, ordered by frequency.
    assert resolve_path(sheet, "columns.Sex.top_k[0].count") == 577
    assert resolve_path(sheet, "columns.Sex.top_k[1].count") == 314


def test_withheld_columns_expose_no_sample_values_by_any_path(titanic):
    for column in titanic.pii_columns:
        with pytest.raises(PathError):
            resolve_path(titanic.factsheet, f"columns.{column}.top_k[0].value")


@pytest.mark.parametrize(
    "path",
    [
        "",
        "nonexistent",
        "columns",
        "columns.Age",
        "columns.NoSuchColumn.null_rate",
        "columns.Age.no_such_field",
        "columns.Sex.numeric.mean",       # non-numeric column has no numeric block
        "columns.Sex.top_k[99].count",    # index past the end
        "columns.Sex.top_k[0].nope",      # no such field on an entry
        "columns.Age.top_k[0].count",     # numeric columns have no top_k
        "correlations.Age",
        "correlations.Age.NoSuchColumn",
        "model_config",                   # pydantic internals must not be reachable
    ],
)
def test_bad_paths_raise_rather_than_returning_none(titanic, path):
    with pytest.raises(PathError):
        resolve_path(titanic.factsheet, path)


def test_column_names_containing_dots_still_resolve():
    """Column segments are recovered from the right, so dotted names work."""
    from datum.factsheet import ColumnProfile, FactSheet

    sheet = FactSheet(
        source_sha256="x", source_name="x.csv", row_count=1, column_count=1,
        columns={
            "a.b": ColumnProfile(
                name="a.b", dtype="int64", kind="numeric",
                null_count=3, null_rate=0.5, distinct_count=1,
            )
        },
    )
    assert resolve_path(sheet, "columns.a.b.null_count") == 3
