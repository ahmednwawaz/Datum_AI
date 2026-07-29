"""LLM-as-judge, scoped to communication quality.

Factual correctness is covered by the rule-based checks. The judge grades only
what those cannot: clarity, and whether a refusal is explained rather than
curt. It runs on a different model from the system under test.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from datum.cache import CacheLayer, hash_key
from datum.config import Settings
from datum.contracts import AgentResult
from datum.llm import ContractError, LLMClient, RefusalError
from datum.logging_setup import log_event

logger = logging.getLogger("datum.judge")

JUDGE_PROMPT_VERSION = "1.0.0"

JUDGE_SYSTEM = """You are grading the *communication quality* of a data analyst's answer.

Someone else has already verified the numbers. Do not re-check arithmetic, and \
do not reward or penalise an answer for being factually right or wrong — that \
is not your job and you do not have the data to judge it.

Score 1-5 on whether this answer would actually help the person who asked:

5 - Directly answers the question asked, in clear prose, with the right amount
    of context and nothing padded.
4 - Clear and useful, with a minor flaw: slightly verbose, or a little vague.
3 - Answers the question but is hard to follow, buries the answer, or leaves an
    obvious follow-up question unaddressed.
2 - Barely responsive: evasive, confusing, or mostly restating the question.
1 - Unhelpful, incoherent, or does not engage with what was asked.

If the analyst declined to answer, grade the *refusal*: a good refusal says
plainly what the data cannot support and, where possible, points to a related
question the data could answer. A bare "I cannot answer that" is a 2 at best,
however correct the decision to refuse was."""


class JudgeVerdict(BaseModel):
    score: int = Field(ge=1, le=5)
    reason: str = Field(description="One or two sentences justifying the score.")

    model_config = {"extra": "forbid"}


def judge_answer(
    llm: LLMClient,
    settings: Settings,
    case: dict[str, Any],
    result: AgentResult,
    *,
    cache: CacheLayer | None = None,
) -> tuple[int | None, str]:
    answer = result.answer
    payload = (
        f"Question asked:\n{case['question']}\n\n"
        f"Analyst's answer:\n{answer.answer_text}\n\n"
        f"Did the analyst decline to answer? {'yes' if answer.refused else 'no'}"
    )
    if answer.refused and answer.refusal_reason:
        payload += f"\nStated reason for declining: {answer.refusal_reason}"

    def compute() -> dict[str, Any]:
        try:
            verdict, _ = llm.parse(
                model=settings.judge_model,
                system=JUDGE_SYSTEM,
                messages=[{"role": "user", "content": payload}],
                schema=JudgeVerdict,
                max_tokens=2000,
            )
            return verdict.model_dump()
        except (RefusalError, ContractError) as exc:
            log_event(logger, "judge_failed", level=logging.WARNING, case=case["id"], error=str(exc)[:120])
            return {"score": None, "reason": f"judge unavailable: {exc}"}

    if cache is not None:
        key = hash_key("judge", settings.judge_model, JUDGE_PROMPT_VERSION, payload)
        data, _ = cache.fetch(key, compute)
    else:
        data = compute()

    return data.get("score"), data.get("reason", "")
