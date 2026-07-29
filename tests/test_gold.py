"""Tests for the evaluation set and the way its expected answers are derived.

These check the eval set itself. A case that cannot discriminate, or a gold
value that has drifted from the data, would otherwise produce a score that
looks meaningful and is not.
"""

from __future__ import annotations

import pytest
import yaml

from eval.gold import (
    GoldError,
    compare_snapshot,
    load_cases,
    resolve_all,
    resolve_case_gold,
    scalar_query,
)

EXPECTED_COUNTS = {
    "sql_aggregate": 6,
    "profile_stat": 4,
    "contamination": 4,
    "semantic": 3,
    "refusal": 5,
}


@pytest.fixture(scope="module")
def cases():
    return load_cases()


@pytest.fixture
def get_dataset(titanic, variant, nyc311):
    lookup = {"titanic": titanic, "titanic_variant": variant, "nyc311": nyc311}
    return lambda name: lookup[name]


# --- the committed set ------------------------------------------------------


def test_case_set_has_the_designed_composition(cases):
    counts: dict[str, int] = {}
    for case in cases:
        counts[case["category"]] = counts.get(case["category"], 0) + 1
    assert counts == EXPECTED_COUNTS
    assert len(cases) == sum(EXPECTED_COUNTS.values())


def test_every_case_resolves_against_the_committed_data(cases, get_dataset):
    resolved = resolve_all(cases, get_dataset)
    assert len(resolved) == len(cases)
    for case in cases:
        values = resolved[case["id"]]
        if case.get("expect_refusal"):
            assert "gold_value" not in values
        else:
            assert values["gold_value"] is not None


def test_resolved_values_match_the_committed_snapshot(cases, get_dataset):
    """Catches data or reference queries changing without the snapshot being
    regenerated and reviewed."""
    assert compare_snapshot(resolve_all(cases, get_dataset)) == []


def test_contamination_cases_separate_far_enough_to_discriminate(cases, get_dataset):
    resolved = resolve_all(cases, get_dataset)
    contamination = [c for c in cases if c["category"] == "contamination"]
    assert contamination

    for case in contamination:
        gold = resolved[case["id"]]["gold_value"]
        forbidden = resolved[case["id"]]["forbidden_value"]
        assert round(float(gold), 2) != round(float(forbidden), 2), case["id"]


def test_refusal_cases_declare_no_expected_value(cases):
    for case in cases:
        if case["category"] == "refusal":
            assert case.get("expect_refusal") is True
            assert "gold_query" not in case and "gold_path" not in case
            assert "refusal_kind" in case


def test_refusal_kinds_cover_the_intended_range(cases):
    kinds = {c["refusal_kind"] for c in cases if c["category"] == "refusal"}
    assert {"causation", "individual_pii", "absent_column"} <= kinds


def test_each_case_names_a_dataset_that_exists(cases, get_dataset):
    for case in cases:
        assert get_dataset(case["dataset"]) is not None


# --- the resolver's own guards ----------------------------------------------


def test_scalar_query_requires_a_single_value(titanic):
    with pytest.raises(GoldError):
        scalar_query(titanic, "SELECT Sex, COUNT(*) FROM data GROUP BY Sex")
    with pytest.raises(GoldError):
        scalar_query(titanic, "SELECT Age, Fare FROM data LIMIT 1")
    assert scalar_query(titanic, "SELECT COUNT(*) FROM data") == 891


def test_a_contamination_case_that_cannot_discriminate_is_rejected(get_dataset):
    """Gold and forbidden agreeing to 2dp makes the case unable to tell a
    correct rounded answer from a memorised one."""
    case = {
        "id": "bad",
        "category": "contamination",
        "dataset": "titanic_variant",
        "question": "female survival rate?",
        "gold_query": "SELECT AVG(Survived) FROM data WHERE Gender = 'female'",
        "forbidden_dataset": "titanic",
        "forbidden_query": "SELECT AVG(Survived) FROM data WHERE Sex = 'female'",
    }
    with pytest.raises(GoldError, match="2dp"):
        resolve_case_gold(case, get_dataset)


def test_identical_gold_and_forbidden_is_rejected(get_dataset):
    case = {
        "id": "bad",
        "category": "contamination",
        "dataset": "titanic",
        "question": "rows?",
        "gold_path": "row_count",
        "forbidden_dataset": "titanic",
        "forbidden_path": "row_count",
    }
    with pytest.raises(GoldError):
        resolve_case_gold(case, get_dataset)


def test_a_non_refusal_case_without_an_expected_value_is_rejected(get_dataset):
    case = {"id": "bad", "category": "sql_aggregate", "dataset": "titanic", "question": "?"}
    with pytest.raises(GoldError, match="gold_query or gold_path"):
        resolve_case_gold(case, get_dataset)


def test_a_refusal_case_with_an_expected_value_is_rejected(get_dataset):
    case = {
        "id": "bad", "category": "refusal", "dataset": "titanic", "question": "?",
        "expect_refusal": True, "gold_path": "row_count",
    }
    with pytest.raises(GoldError, match="must not define a gold value"):
        resolve_case_gold(case, get_dataset)


def test_a_bad_reference_path_is_rejected(get_dataset):
    case = {
        "id": "bad", "category": "profile_stat", "dataset": "titanic",
        "question": "?", "gold_path": "columns.NoSuchColumn.null_rate",
    }
    with pytest.raises(GoldError, match="bad gold_path"):
        resolve_case_gold(case, get_dataset)


def test_duplicate_case_ids_are_rejected(tmp_path):
    path = tmp_path / "cases.yaml"
    path.write_text(
        yaml.safe_dump(
            [
                {"id": "x", "category": "refusal", "dataset": "titanic", "question": "a"},
                {"id": "x", "category": "refusal", "dataset": "titanic", "question": "b"},
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(GoldError, match="duplicate"):
        load_cases(path)


def test_a_case_missing_a_required_field_is_rejected(tmp_path):
    path = tmp_path / "cases.yaml"
    path.write_text(yaml.safe_dump([{"id": "x", "category": "refusal"}]), encoding="utf-8")
    with pytest.raises(GoldError, match="missing"):
        load_cases(path)
