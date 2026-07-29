"""Tool behaviour and the guards around the query surface."""

from __future__ import annotations

import pytest

from datum.tools import (
    SQLGuardError,
    get_column_profile,
    lookup_data_dictionary,
    run_sql,
    validate_sql,
)


# --- SQL guard --------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE data",
        "UPDATE data SET Age = 1",
        "DELETE FROM data",
        "INSERT INTO data VALUES (1)",
        "ALTER TABLE data ADD COLUMN x INT",
        "SELECT 1; DELETE FROM data",
        "PRAGMA table_info(data)",
        "ATTACH DATABASE 'other.db' AS o",
        "",
        "   ",
    ],
)
def test_guard_rejects_non_read_statements(sql):
    with pytest.raises(SQLGuardError):
        validate_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM data",
        "  select Age from data where Age > 30  ",
        "WITH x AS (SELECT Age FROM data) SELECT AVG(Age) FROM x",
        "SELECT COUNT(*) FROM data;",  # a single trailing semicolon is fine
    ],
)
def test_guard_allows_read_statements(sql):
    assert validate_sql(sql)


def test_engine_rejects_writes_even_if_the_guard_were_bypassed(titanic):
    """The guard is not the only control; the connection is query-only."""
    import sqlite3

    with pytest.raises(sqlite3.OperationalError):
        titanic.connection.execute("DROP TABLE data")


# --- PII exclusion ----------------------------------------------------------


def test_pii_columns_are_absent_from_the_query_surface(titanic):
    assert set(titanic.pii_columns) == {"Name", "Ticket", "Cabin"}
    for column in titanic.pii_columns:
        record = run_sql(titanic, f"SELECT {column} FROM data LIMIT 1", "q", 10)
        assert record.error is not None
        assert "no such column" in record.error.lower()


def test_pii_cannot_be_reached_by_selecting_everything(titanic):
    record = run_sql(titanic, "SELECT * FROM data LIMIT 1", "q", 10)
    assert record.error is None
    assert not set(record.columns) & set(titanic.pii_columns)


def test_analytical_columns_are_not_mistaken_for_personal_data(titanic, variant, nyc311):
    """A name-substring rule alone would withhold these and break analysis."""
    for dataset, column in [
        (titanic, "Pclass"),
        (variant, "TicketClass"),
        (variant, "Gender"),
        (nyc311, "agency_name"),
        (nyc311, "complaint_type"),
        (nyc311, "descriptor"),
        (nyc311, "incident_zip"),
    ]:
        assert column not in dataset.pii_columns, column
        assert run_sql(dataset, f"SELECT {column} FROM data LIMIT 1", "q", 5).error is None


def test_identifying_columns_are_withheld(nyc311):
    for column in ("incident_address", "street_name", "latitude", "longitude"):
        assert column in nyc311.pii_columns, column


def test_profile_of_a_withheld_column_gives_metadata_but_no_samples(titanic):
    payload = get_column_profile(titanic, ["Cabin"])["columns"]["Cabin"]
    assert payload["is_candidate_pii"] is True
    assert payload["null_count"] > 0
    assert "top_k" not in payload
    assert "note" in payload


def test_profile_reports_unknown_columns_rather_than_failing(titanic):
    payload = get_column_profile(titanic, ["Age", "NotAColumn"])
    assert "Age" in payload["columns"]
    assert payload["unknown_columns"] == ["NotAColumn"]
    assert "available_columns" in payload


# --- query execution --------------------------------------------------------


def test_row_cap_truncates_and_reports(titanic):
    record = run_sql(titanic, "SELECT PassengerId FROM data", "q1", 5)
    assert len(record.rows) == 5
    assert record.truncated is True


def test_failed_query_is_reported_not_raised(titanic):
    record = run_sql(titanic, "SELECT nope FROM data", "q1", 5)
    assert record.error is not None
    assert record.rows == []


def test_cell_lookup_matches_returned_rows(titanic):
    record = run_sql(
        titanic, "SELECT Sex, COUNT(*) n FROM data GROUP BY Sex ORDER BY Sex", "q1", 10
    )
    assert record.cell(0, "Sex") == "female"
    assert record.cell(0, "n") == 314
    with pytest.raises(KeyError):
        record.cell(99, "n")
    with pytest.raises(KeyError):
        record.cell(0, "missing")


# --- dictionary retrieval ---------------------------------------------------


def test_lookup_finds_the_entry_for_a_column(titanic):
    matches = lookup_data_dictionary(titanic, "SibSp")["matches"]
    assert matches
    assert "siblings" in matches[0].lower()


def test_lookup_ranks_the_named_column_above_incidental_mentions(titanic):
    """Parch is mentioned inside several entries; its own entry should win."""
    top = lookup_data_dictionary(titanic, "Parch")["matches"][0]
    assert "**Parch**" in top


def test_lookup_matches_domain_wording_not_only_column_names(titanic):
    text = " ".join(lookup_data_dictionary(titanic, "travelling with family")["matches"])
    assert "SibSp" in text and "Parch" in text


def test_lookup_of_an_unknown_term_offers_the_column_list(titanic):
    result = lookup_data_dictionary(titanic, "quantum chromodynamics")
    assert result["matches"] == []
    assert "Embarked" in result["hint"]


def test_variant_dictionary_documents_the_renamed_columns(variant):
    text = " ".join(lookup_data_dictionary(variant, "TicketClass")["matches"])
    assert "Pclass" in text  # the entry explains what it was called before
