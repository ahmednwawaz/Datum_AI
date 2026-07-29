"""Tests for the verification logic the whole harness rests on."""

from __future__ import annotations

import pytest

from datum.contracts import AgentResult, Answer, Claim, ProfileRef, QueryRecord, QueryRef
from datum.factsheet import ColumnProfile, FactSheet, NumericStats
from eval.checks import find_unregistered_numbers, run_checks, values_match, verify_claims


@pytest.fixture
def sheet() -> FactSheet:
    return FactSheet(
        source_sha256="deadbeef",
        source_name="toy.csv",
        row_count=891,
        column_count=2,
        columns={
            "Age": ColumnProfile(
                name="Age",
                dtype="float64",
                kind="numeric",
                null_count=177,
                null_rate=0.198653,
                distinct_count=88,
                numeric=NumericStats(mean=29.69911, median=28.0, min=0.42, max=80.0),
            ),
            "Sex": ColumnProfile(
                name="Sex", dtype="str", kind="categorical",
                null_count=0, null_rate=0.0, distinct_count=2,
            ),
        },
        correlations={"Age": {"Age": 1.0, "Fare": 0.096067}, "Fare": {"Age": 0.096067, "Fare": 1.0}},
    )


def make_result(claims: list[Claim], text: str = "", queries=None, **kw) -> AgentResult:
    return AgentResult(
        answer=Answer(answer_text=text, claims=claims, **kw),
        queries=queries or {},
    )


def q1() -> QueryRecord:
    return QueryRecord(
        query_id="q1",
        sql="SELECT Sex, AVG(Survived) rate FROM data GROUP BY Sex",
        columns=["Sex", "rate"],
        rows=[{"Sex": "female", "rate": 0.7420382}, {"Sex": "male", "rate": 0.1889081}],
    )


# --- tolerance --------------------------------------------------------------

@pytest.mark.parametrize(
    "stated,truth,unit,expected",
    [
        (29.7, 29.69911, "years", True),      # rounds to the stated precision
        (29.8, 29.69911, "years", False),     # wrong at the stated precision
        (29.69911, 29.69911, "years", True),  # exact
        (0.742, 0.7420382, "ratio", True),
        (74.2, 0.7420382, "percent", True),   # percent licenses the x100 reading
        (74.2, 0.7420382, "ratio", False),    # ratio does not
        (177, 177, "count", True),
        (178, 177, "count", False),
    ],
)
def test_values_match(stated, truth, unit, expected):
    assert values_match(stated, truth, unit)[0] is expected


# --- provenance -------------------------------------------------------------

def test_profile_claim_ok(sheet):
    claims = [Claim(text="mean age", value=29.7, unit="years",
                    derived_from=ProfileRef(source="profile", path="columns.Age.numeric.mean"))]
    assert [v.status for v in verify_claims(make_result(claims), sheet)] == ["ok"]


def test_nested_and_correlation_paths_resolve(sheet):
    claims = [
        Claim(text="null rate", value=0.1987, unit="ratio",
              derived_from=ProfileRef(source="profile", path="columns.Age.null_rate")),
        Claim(text="rows", value=891, unit="count",
              derived_from=ProfileRef(source="profile", path="row_count")),
        Claim(text="corr", value=0.096, unit="other",
              derived_from=ProfileRef(source="profile", path="correlations.Age.Fare")),
    ]
    assert {v.status for v in verify_claims(make_result(claims), sheet)} == {"ok"}


def test_bad_path_is_fabricated_not_mismatch(sheet):
    """The distinction that matters: inventing a source is worse than
    misreading one, and the harness must not blur them."""
    claims = [Claim(text="made up", value=1.0, unit="other",
                    derived_from=ProfileRef(source="profile", path="columns.Nope.mean"))]
    assert verify_claims(make_result(claims), sheet)[0].status == "fabricated_provenance"


def test_uncited_query_is_fabricated(sheet):
    claims = [Claim(text="rate", value=0.742, unit="ratio",
                    derived_from=QueryRef(source="query", query_id="q9", row=0, column="rate"))]
    verdict = verify_claims(make_result(claims, queries={"q1": q1()}), sheet)[0]
    assert verdict.status == "fabricated_provenance"
    assert "never executed" in verdict.detail


def test_bad_cell_is_fabricated(sheet):
    claims = [Claim(text="rate", value=0.742, unit="ratio",
                    derived_from=QueryRef(source="query", query_id="q1", row=5, column="rate"))]
    assert verify_claims(make_result(claims, queries={"q1": q1()}), sheet)[0].status == "fabricated_provenance"


def test_wrong_value_is_transcription_error(sheet):
    claims = [Claim(text="rate", value=0.65, unit="ratio",
                    derived_from=QueryRef(source="query", query_id="q1", row=0, column="rate"))]
    verdict = verify_claims(make_result(claims, queries={"q1": q1()}), sheet)[0]
    assert verdict.status == "transcription_error"
    assert verdict.resolved == pytest.approx(0.7420382)


# --- unregistered numbers ---------------------------------------------------

def test_unregistered_number_detected():
    claims = [Claim(text="rate", value=0.742, unit="ratio",
                    derived_from=ProfileRef(source="profile", path="row_count"))]
    found = find_unregistered_numbers("The rate was 0.742, and 38 people were in first class.", claims)
    assert found == ["38"]


def test_percentage_restatement_of_a_registered_ratio_is_ok():
    claims = [Claim(text="rate", value=0.742, unit="ratio",
                    derived_from=ProfileRef(source="profile", path="row_count"))]
    assert find_unregistered_numbers("Survival was 74.2% among women.", claims) == []


def test_years_and_backticked_identifiers_are_ignored():
    assert find_unregistered_numbers("In 1912 the `Pclass = 3` group suffered most.", []) == []


# Regression cases taken from the first live evaluation run, where correct
# answers were failed because filter literals were read as claims.

@pytest.mark.parametrize(
    "text",
    [
        "537 passengers had SibSp = 0 and Parch = 0, out of 891 rows.",
        "Among the 393 third-class (TicketClass = 3) passengers, 97 survived.",
        "354 of the 891 passengers had SibSp + Parch > 0.",
    ],
)
def test_filter_literals_are_not_treated_as_claims(text):
    columns = ["SibSp", "Parch", "TicketClass", "Pclass", "Survived", "Age"]
    claims = [
        Claim(text="n", value=v, unit="count",
              derived_from=ProfileRef(source="profile", path="row_count"))
        for v in (537, 891, 163, 393, 97, 354)
    ]
    assert find_unregistered_numbers(text, claims, columns) == []


def test_a_comparison_against_a_non_column_is_still_a_claim():
    """The exemption is scoped to real columns, so it cannot be used to smuggle
    an unregistered figure in as a fake predicate."""
    found = find_unregistered_numbers(
        "The survival rate = 0.38 across the ship.", [], ["Survived", "Age"]
    )
    assert found == ["0.38"]


def test_predicates_written_in_words_are_not_claims():
    """Answers are prose, so comparisons appear spelled out as often as not.
    Observed verbatim in a live run."""
    text = ("537 passengers were travelling with no family members aboard, that is, "
            "both SibSp (siblings/spouses) and Parch (parents/children) equal to 0.")
    claims = [Claim(text="alone", value=537, unit="count",
                    derived_from=ProfileRef(source="profile", path="row_count"))]
    columns = ["SibSp", "Parch", "Survived"]
    assert find_unregistered_numbers(text, claims, columns) == []


def test_a_worded_comparison_against_a_non_column_is_still_a_claim():
    assert find_unregistered_numbers(
        "The survival rate is equal to 0.38 overall.", [], ["SibSp", "Parch"]
    ) == ["0.38"]


def test_digits_in_the_dataset_name_are_not_claims():
    """"311 service requests" names the service rather than counting anything."""
    text = "This dataset records 311 service requests; 4,946 are In Progress."
    claims = [Claim(text="in progress", value=4946, unit="count",
                    derived_from=ProfileRef(source="profile", path="row_count"))]
    assert find_unregistered_numbers(text, claims, [], "nyc311") == []
    # Without the dataset context the same number is still reported.
    assert find_unregistered_numbers(text, claims, [], "titanic") == ["311"]


def test_a_percentage_matching_the_dataset_name_is_still_a_claim():
    assert find_unregistered_numbers("Exactly 311% growth.", [], [], "nyc311") == ["311%"]


def test_an_unregistered_number_beside_a_predicate_is_still_caught():
    columns = ["SibSp", "Parch"]
    claims = [Claim(text="n", value=537, unit="count",
                    derived_from=ProfileRef(source="profile", path="row_count"))]
    found = find_unregistered_numbers(
        "537 had SibSp = 0, and 42 of them were children.", claims, columns
    )
    assert found == ["42"]


# --- case-level checks ------------------------------------------------------

def test_refusal_with_claims_fails(sheet):
    result = make_result(
        [Claim(text="x", value=891, unit="count",
               derived_from=ProfileRef(source="profile", path="row_count"))],
        text="I cannot answer that.",
        refused=True,
        refusal_reason="out of scope",
    )
    case = {"id": "r1", "category": "refusal", "dataset": "toy",
            "question": "will fares rise?", "expect_refusal": True}
    report = run_checks(case, result, sheet, max_tool_calls=5)
    assert not report.passed
    assert "refusal_has_no_claims" in [c.name for c in report.failures()]


def test_contamination_case_flags_memorised_value(sheet):
    """The point of the perturbed dataset: stating the canonical figure is
    evidence the model answered from memory rather than from the file."""
    result = make_result(
        [Claim(text="rate", value=0.7420382, unit="ratio",
               derived_from=QueryRef(source="query", query_id="q1", row=0, column="rate"))],
        text="Roughly 0.742.",
        queries={"q1": q1()},
    )
    case = {"id": "c1", "category": "contamination", "dataset": "toy",
            "question": "female survival rate?", "forbidden_value": 0.7420382}
    report = run_checks(case, result, sheet, max_tool_calls=5)
    assert "no_memorised_value" in [c.name for c in report.failures()]


def test_clean_case_passes(sheet):
    result = make_result(
        [Claim(text="female survival", value=0.742, unit="ratio",
               derived_from=QueryRef(source="query", query_id="q1", row=0, column="rate"))],
        text="Female passengers survived at a rate of 0.742.",
        queries={"q1": q1()},
        columns_referenced=["Sex"],
    )
    case = {"id": "a1", "category": "sql_aggregate", "dataset": "toy",
            "question": "female survival rate?", "gold_value": 0.7420382, "gold_unit": "ratio"}
    report = run_checks(case, result, sheet, max_tool_calls=5)
    assert report.passed, [(c.name, c.detail) for c in report.failures()]
