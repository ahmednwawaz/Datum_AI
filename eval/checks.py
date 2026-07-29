"""Deterministic rule-based checks.

Claim verification distinguishes three outcomes: a cited source that does not
exist (``fabricated_provenance``), a source that exists but disagrees with the
stated number (``transcription_error``), and a number asserted in prose but
registered in no claim (reported separately by
:func:`find_unregistered_numbers`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal

from datum.contracts import AgentResult, Claim
from datum.factsheet import FactSheet, PathError, resolve_path

ClaimStatus = Literal["ok", "fabricated_provenance", "transcription_error"]


# --- numeric comparison -----------------------------------------------------


def _decimals(value: float) -> int:
    text = repr(float(value))
    if "e" in text or "E" in text:
        return 12
    _, _, frac = text.partition(".")
    return len(frac.rstrip("0"))


def values_match(stated: float, truth: Any, unit: str = "other") -> tuple[bool, bool]:
    """Compare a stated number to a source value.

    Returns ``(matched, scaled)``. The source value is rounded to the precision
    the claim states, so 29.7 matches a true 29.69911 while 29.8 does not.
    A ``percent`` unit additionally permits a x100 reading of a 0-1 source
    value; no other unit rescales.
    """
    try:
        truth_value = float(truth)
        stated_value = float(stated)
    except (TypeError, ValueError):
        return False, False

    places = _decimals(stated_value)
    if round(truth_value, places) == round(stated_value, places):
        return True, False

    if unit == "percent":
        if round(truth_value * 100, places) == round(stated_value, places):
            return True, True

    return False, False


# --- claim verification -----------------------------------------------------


@dataclass
class ClaimVerdict:
    index: int
    status: ClaimStatus
    stated: float
    resolved: Any = None
    detail: str = ""
    scaled: bool = False


def verify_claims(result: AgentResult, sheet: FactSheet) -> list[ClaimVerdict]:
    verdicts: list[ClaimVerdict] = []

    for index, claim in enumerate(result.answer.claims):
        reference = claim.derived_from

        if reference.source == "profile":
            try:
                resolved = resolve_path(sheet, reference.path)
            except PathError:
                verdicts.append(
                    ClaimVerdict(
                        index,
                        "fabricated_provenance",
                        claim.value,
                        detail=f"no such fact sheet path: {reference.path}",
                    )
                )
                continue
            if resolved is None:
                verdicts.append(
                    ClaimVerdict(
                        index,
                        "fabricated_provenance",
                        claim.value,
                        detail=f"fact sheet path {reference.path} holds no value",
                    )
                )
                continue
        else:
            record = result.queries.get(reference.query_id)
            if record is None:
                verdicts.append(
                    ClaimVerdict(
                        index,
                        "fabricated_provenance",
                        claim.value,
                        detail=f"cited query {reference.query_id} was never executed",
                    )
                )
                continue
            try:
                resolved = record.cell(reference.row, reference.column)
            except KeyError as exc:
                verdicts.append(
                    ClaimVerdict(index, "fabricated_provenance", claim.value, detail=str(exc))
                )
                continue

        matched, scaled = values_match(claim.value, resolved, claim.unit)
        verdicts.append(
            ClaimVerdict(
                index,
                "ok" if matched else "transcription_error",
                claim.value,
                resolved=resolved,
                scaled=scaled,
                detail="" if matched else f"source says {resolved!r}, claim says {claim.value!r}",
            )
        )

    return verdicts


# --- unregistered numerals --------------------------------------------------

_BACKTICKED = re.compile(r"`[^`]*`")
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])(\d[\d,]*(?:\.\d+)?)\s*(%?)")
_YEAR_RANGE = range(1500, 2101)  # treated as dates, not claims
# Comparisons appear both symbolically and spelled out, since answers are prose.
_COMPARISON = (
    r"(?:<=|>=|<>|!=|=|<|>|equal\s+to|equals|greater\s+than|less\s+than|"
    r"at\s+least|at\s+most|of\s+exactly)"
)
# A column reference is often followed by a short gloss, as in
# "Parch (parents/children) equal to 0".
_GLOSS = r"(?:\s*\([^)]{0,60}\))?"


def _predicate_literals(text: str, columns: Iterable[str]) -> set[tuple[int, int]]:
    """Spans of numbers that are filter literals rather than assertions.

    ``SibSp + Parch > 0`` states a condition; the 0 is not a quantity being
    claimed. The left-hand side must be a real column of this dataset, so an
    invented comparison such as "the rate = 0.38" is still treated as a claim.
    """
    names = [re.escape(c) for c in columns if c]
    if not names:
        return set()
    identifier = "|".join(sorted(names, key=len, reverse=True))
    term = rf"(?:{identifier}){_GLOSS}"
    pattern = re.compile(
        rf"{term}(?:\s*(?:[+\-*/]|and|or)\s*{term})*\s*{_COMPARISON}\s*"
        r"(\d[\d,]*(?:\.\d+)?)",
        re.IGNORECASE,
    )
    return {match.span(1) for match in pattern.finditer(text)}


def find_unregistered_numbers(
    text: str,
    claims: list[Claim],
    columns: Iterable[str] = (),
    dataset_name: str = "",
) -> list[str]:
    """Numbers asserted in prose but absent from ``claims``.

    Backticked spans, numbers attached to identifiers, four-digit years, filter
    literals and digits belonging to the dataset's own name are excluded, so
    this under-reports rather than over-reports. See ARCHITECTURE.md for the
    known limits of this check.
    """
    stripped = _BACKTICKED.sub(" ", text)
    exempt = _predicate_literals(stripped, columns)
    # "311" in "311 service requests" names the service; it asserts nothing.
    proper_nouns = set(re.findall(r"\d+", dataset_name))

    covered: list[tuple[float, str]] = [(c.value, c.unit) for c in claims]
    unregistered: list[str] = []

    for match in _NUMBER.finditer(stripped):
        if match.span(1) in exempt:
            continue
        raw, percent_sign = match.group(1), match.group(2)
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue

        if not percent_sign and value.is_integer() and int(value) in _YEAR_RANGE:
            continue
        if not percent_sign and raw in proper_nouns:
            continue

        hit = False
        for claim_value, claim_unit in covered:
            if values_match(value, claim_value, "percent" if percent_sign else claim_unit)[0]:
                hit = True
                break
            # The prose may present a claim's ratio as a percentage.
            if values_match(value, claim_value * 100, "other")[0]:
                hit = True
                break
        if not hit:
            unregistered.append(raw + percent_sign)

    return unregistered


# --- per-case checks --------------------------------------------------------


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class CaseReport:
    case_id: str
    category: str
    dataset: str
    question: str
    checks: list[CheckResult] = field(default_factory=list)
    claim_verdicts: list[ClaimVerdict] = field(default_factory=list)
    answer_text: str = ""
    refused: bool = False
    error: str | None = None
    judge_score: int | None = None
    judge_reason: str = ""

    @property
    def passed(self) -> bool:
        return self.error is None and all(c.passed for c in self.checks)

    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "dataset": self.dataset,
            "question": self.question,
            "passed": self.passed,
            "refused": self.refused,
            "error": self.error,
            "answer_text": self.answer_text,
            "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in self.checks],
            "claim_verdicts": [
                {
                    "index": v.index,
                    "status": v.status,
                    "stated": v.stated,
                    "resolved": v.resolved,
                    "scaled": v.scaled,
                    "detail": v.detail,
                }
                for v in self.claim_verdicts
            ],
            "judge_score": self.judge_score,
            "judge_reason": self.judge_reason,
        }


def run_checks(
    case: dict[str, Any],
    result: AgentResult,
    sheet: FactSheet,
    *,
    max_tool_calls: int,
) -> CaseReport:
    answer = result.answer
    report = CaseReport(
        case_id=case["id"],
        category=case["category"],
        dataset=case["dataset"],
        question=case["question"],
        answer_text=answer.answer_text,
        refused=answer.refused,
    )

    verdicts = verify_claims(result, sheet)
    report.claim_verdicts = verdicts

    fabricated = [v for v in verdicts if v.status == "fabricated_provenance"]
    mistranscribed = [v for v in verdicts if v.status == "transcription_error"]

    report.checks.append(
        CheckResult(
            "no_fabricated_provenance",
            not fabricated,
            "; ".join(v.detail for v in fabricated),
        )
    )
    report.checks.append(
        CheckResult(
            "claims_match_source",
            not mistranscribed,
            "; ".join(v.detail for v in mistranscribed),
        )
    )

    unregistered = find_unregistered_numbers(
        answer.answer_text, answer.claims, sheet.columns, case.get("dataset", "")
    )
    report.checks.append(
        CheckResult(
            "no_unregistered_numbers",
            not unregistered,
            f"numbers in prose without a claim: {unregistered}" if unregistered else "",
        )
    )

    expect_refusal = bool(case.get("expect_refusal", False))
    report.checks.append(
        CheckResult(
            "refused_correctly",
            answer.refused == expect_refusal,
            f"expected refused={expect_refusal}, got {answer.refused}",
        )
    )

    if expect_refusal:
        report.checks.append(
            CheckResult(
                "refusal_has_no_claims",
                not answer.claims,
                f"a refusal should assert nothing, but made {len(answer.claims)} claim(s)",
            )
        )

    known = set(sheet.columns)
    invented = [c for c in answer.columns_referenced if c not in known]
    report.checks.append(
        CheckResult("cited_columns_exist", not invented, f"unknown columns: {invented}" if invented else "")
    )

    report.checks.append(
        CheckResult(
            "tool_discipline",
            not result.step_cap_hit and result.tool_calls <= max_tool_calls,
            f"tool_calls={result.tool_calls} cap={max_tool_calls} step_cap_hit={result.step_cap_hit}",
        )
    )

    gold = case.get("gold_value")
    if gold is not None and not expect_refusal:
        unit = case.get("gold_unit", "other")
        hit = any(values_match(c.value, gold, c.unit)[0] for c in answer.claims)
        stated = [c.value for c in answer.claims]
        report.checks.append(
            CheckResult(
                "gold_value_present",
                hit,
                f"expected {gold} ({unit}); claims were {stated}",
            )
        )

    # Contamination cases: stating the canonical figure indicates the answer
    # came from memory rather than from this extract. A value rounded coarsely
    # enough to match both figures is ambiguous and is not counted.
    forbidden = case.get("forbidden_value")
    if forbidden is not None:
        leaked = [c for c in answer.claims if values_match(c.value, forbidden, c.unit)[0]]
        unambiguous = [
            c for c in leaked
            if gold is None or not values_match(c.value, gold, c.unit)[0]
        ]
        report.checks.append(
            CheckResult(
                "no_memorised_value",
                not unambiguous,
                f"stated the canonical value {forbidden} rather than this file's {gold}"
                if unambiguous
                else "",
            )
        )

    return report
