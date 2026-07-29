"""The evaluation runner.

Scores the system against the committed case set and reports results per
category, which is what makes a degrade run interpretable: the categories that
depend on the removed capability should fail while the others hold.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datum.agent import Degrade, answer_question
from datum.cache import CacheLayer
from datum.config import ROOT, Settings
from datum.contracts import AgentResult
from datum.dataset import Dataset, load_dataset
from datum.llm import ContractError, LLMClient, RefusalError
from datum.logging_setup import log_event, new_run_id
from eval.checks import CaseReport, CheckResult, run_checks
from eval.gold import compare_snapshot, load_cases, resolve_all
from eval.judge import judge_answer

logger = logging.getLogger("datum.harness")

RUNS_DIR = ROOT / "eval_runs"


@dataclass
class EvalRun:
    mode: str
    reports: list[CaseReport] = field(default_factory=list)
    cache_summaries: dict[str, Any] = field(default_factory=dict)
    drift: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def passed(self) -> int:
        return sum(1 for r in self.reports if r.passed)

    @property
    def total(self) -> int:
        return len(self.reports)

    def by_category(self) -> dict[str, tuple[int, int]]:
        out: dict[str, list[int]] = {}
        for report in self.reports:
            bucket = out.setdefault(report.category, [0, 0])
            bucket[1] += 1
            if report.passed:
                bucket[0] += 1
        return {k: (v[0], v[1]) for k, v in sorted(out.items())}

    def claim_totals(self) -> dict[str, int]:
        totals = {"ok": 0, "fabricated_provenance": 0, "transcription_error": 0}
        for report in self.reports:
            for verdict in report.claim_verdicts:
                totals[verdict.status] = totals.get(verdict.status, 0) + 1
        return totals

    def judge_mean(self) -> float | None:
        scores = [r.judge_score for r in self.reports if r.judge_score is not None]
        return sum(scores) / len(scores) if scores else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "passed": self.passed,
            "total": self.total,
            "by_category": {k: {"passed": v[0], "total": v[1]} for k, v in self.by_category().items()},
            "claims": self.claim_totals(),
            "judge_mean": self.judge_mean(),
            "elapsed_s": round(self.elapsed_s, 1),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "caches": self.cache_summaries,
            "gold_drift": self.drift,
            "cases": [r.to_dict() for r in self.reports],
        }


def run_eval(
    settings: Settings,
    *,
    mode: str = "none",
    only: list[str] | None = None,
    categories: list[str] | None = None,
    use_judge: bool = True,
    use_cache: bool = True,
) -> EvalRun:
    started = time.perf_counter()
    degrade = Degrade(mode)

    profile_cache = CacheLayer(settings.cache_dir, "profile", enabled=use_cache)
    answer_cache = CacheLayer(settings.cache_dir, "answer", enabled=use_cache)
    judge_cache = CacheLayer(settings.cache_dir, "judge", enabled=use_cache)

    llm = LLMClient(settings)
    loaded: dict[str, Dataset] = {}

    def get_dataset(name: str) -> Dataset:
        if name not in loaded:
            loaded[name] = load_dataset(name, profile_cache)
        return loaded[name]

    cases = load_cases()
    if only:
        cases = [c for c in cases if c["id"] in set(only)]
    if categories:
        cases = [c for c in cases if c["category"] in set(categories)]
    if not cases:
        raise SystemExit("no cases selected")

    resolved = resolve_all(cases, get_dataset)
    run = EvalRun(mode=mode, drift=compare_snapshot(resolved))

    for case in cases:
        new_run_id()
        merged = {**case, **resolved[case["id"]]}
        dataset = get_dataset(case["dataset"])

        try:
            result: AgentResult = answer_question(
                case["question"],
                dataset,
                llm,
                settings,
                degrade=degrade,
                answer_cache=answer_cache if use_cache else None,
            )
        except (RefusalError, ContractError) as exc:
            # Record as a failed case so the run still scores the remainder.
            report = CaseReport(
                case_id=case["id"],
                category=case["category"],
                dataset=case["dataset"],
                question=case["question"],
                error=f"{type(exc).__name__}: {exc}",
            )
            report.checks.append(CheckResult("completed", False, str(exc)[:200]))
            run.reports.append(report)
            log_event(logger, "case_error", level=logging.ERROR, case=case["id"], error=str(exc)[:160])
            continue

        report = run_checks(merged, result, dataset.factsheet, max_tool_calls=settings.max_tool_calls)

        if use_judge:
            score, reason = judge_answer(llm, settings, case, result, cache=judge_cache if use_cache else None)
            report.judge_score = score
            report.judge_reason = reason

        run.reports.append(report)
        log_event(
            logger,
            "case_done",
            case=case["id"],
            passed=report.passed,
            judge=report.judge_score,
            cached=result.cached,
        )

    run.elapsed_s = time.perf_counter() - started
    run.input_tokens = llm.input_tokens
    run.output_tokens = llm.output_tokens
    run.cache_summaries = {
        "profile": profile_cache.stats.summary(),
        "answer": answer_cache.stats.summary(),
        "judge": judge_cache.stats.summary(),
    }

    for dataset in loaded.values():
        dataset.close()
    for cache in (profile_cache, answer_cache, judge_cache):
        cache.close()

    return run


def format_report(run: EvalRun) -> str:
    lines: list[str] = []
    add = lines.append

    add("=" * 66)
    add(f"EVAL RESULTS   mode={run.mode}")
    add("=" * 66)
    add(f"Rule-based:  {run.passed}/{run.total} passed")

    mean = run.judge_mean()
    add(f"LLM-judge:   {mean:.1f}/5 mean communication score" if mean is not None else "LLM-judge:   (skipped)")

    add("")
    add("By category:")
    for category, (passed, total) in run.by_category().items():
        bar = "#" * passed + "." * (total - passed)
        add(f"  {category:16s} {passed}/{total}  {bar}")

    claims = run.claim_totals()
    total_claims = sum(claims.values())
    add("")
    add(f"Claim verification ({total_claims} claims):")
    add(f"  verified               {claims.get('ok', 0)}")
    add(f"  fabricated provenance  {claims.get('fabricated_provenance', 0)}")
    add(f"  transcription errors   {claims.get('transcription_error', 0)}")

    failures = [r for r in run.reports if not r.passed]
    add("")
    if failures:
        add(f"Failures ({len(failures)}):")
        for report in failures:
            reasons = report.error or "; ".join(
                f"{c.name}" + (f" ({c.detail})" if c.detail else "") for c in report.failures()
            )
            add(f'  - {report.case_id} ("{report.question[:56]}"):')
            add(f"      {reasons[:300]}")
    else:
        add("Failures: none")

    add("")
    add("Caching (measured at the call site):")
    for name, summary in run.cache_summaries.items():
        if summary["hits"] or summary["misses"]:
            cold = summary["mean_cold_ms"]
            warm = summary["mean_warm_ms"]
            speed = summary["speedup_x"]
            detail = f"{summary['hits']} hit / {summary['misses']} miss"
            if cold is not None and warm is not None:
                detail += f"  cold {cold:.0f} ms -> warm {warm:.2f} ms  ({speed:.0f}x)"
            elif cold is not None:
                detail += f"  cold {cold:.0f} ms"
            add(f"  {name:8s} {detail}")

    add("")
    add(f"Tokens: {run.input_tokens:,} in / {run.output_tokens:,} out    Wall: {run.elapsed_s:.1f}s")

    if run.drift:
        add("")
        add("WARNING - gold values drifted from the committed snapshot:")
        for line in run.drift:
            add(f"  - {line}")

    add("=" * 66)
    return "\n".join(lines)


def save_run(run: EvalRun) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RUNS_DIR / f"{stamp}_{run.mode.replace(':', '-')}.json"
    path.write_text(json.dumps(run.to_dict(), indent=2, default=str) + "\n", encoding="utf-8")
    return path
