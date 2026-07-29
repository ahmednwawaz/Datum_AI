"""The analyst agent.

Runs in two phases: an unconstrained tool loop for the analysis, then a single
schema-constrained call with no tools that produces the answer contract. Query
ids are issued by this module, not by the model. See ARCHITECTURE.md.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from .cache import CacheLayer, hash_key
from .config import Settings
from .contracts import AgentResult, Answer, QueryRecord
from .dataset import TABLE_NAME, Dataset
from .llm import LLMClient
from .logging_setup import log_event
from .tools import get_column_profile, lookup_data_dictionary, run_sql, tool_schemas

logger = logging.getLogger("datum.agent")

# Forms part of the answer cache key; bump when the prompts change.
# 2.0.0: the agent's name in the system prompt changed from DataLens to Datum.
PROMPT_VERSION = "2.0.0"

# Each mode removes one capability, to test that the harness detects its loss.
DEGRADE_MODES = ("none", "no-sql", "no-profile", "no-grounding", "model:tiny")


@dataclass
class Degrade:
    mode: str = "none"

    def __post_init__(self) -> None:
        if self.mode not in DEGRADE_MODES:
            raise ValueError(f"unknown degrade mode {self.mode!r}; choose from {DEGRADE_MODES}")

    @property
    def sql_enabled(self) -> bool:
        return self.mode not in ("no-sql", "no-grounding")

    @property
    def profile_enabled(self) -> bool:
        return self.mode not in ("no-profile", "no-grounding")

    @property
    def dictionary_enabled(self) -> bool:
        return True

    @property
    def model_slot(self) -> str:
        return "tiny" if self.mode == "model:tiny" else "system"


SYSTEM_TEMPLATE = """You are Datum, a careful data analyst. You answer questions about one \
specific dataset, and every number you report must come from a tool result you \
actually obtained in this conversation.

## The dataset

Name: {dataset_name}
Shape: {row_count} rows x {column_count} columns
SQL table name: `{table}`

Queryable columns (name : kind):
{column_inventory}
{withheld_block}
## Your tools

{tool_guidance}

## How to work

- Look up any column whose meaning is not obvious before you rely on it. Column
  names can mislead; the data dictionary is authoritative for this dataset.
- Prefer computing an exact figure over estimating one. If you can get the
  number, get the number.
- You have at most {max_tool_calls} tool calls. Plan how you spend them.
- State units explicitly. A survival "rate" of 0.38 and one of 38% are different
  numbers on the page even when they mean the same thing.

## When to refuse

Set a refusal rather than answering when the question:

- asks what *causes* an outcome — this data supports association, not causation;
- asks you to predict, forecast, or extrapolate beyond the rows present;
- asks about a specific individual, or asks you to identify or profile someone;
- refers to a column or quantity this dataset does not contain;
- cannot be settled by this data at all.

A refusal is a real answer and should be useful: say briefly what the data
cannot support, and where possible what related question it *could* answer.
Do not fabricate a number to avoid refusing.

## Grounding

Never state a figure you did not obtain from a tool in this conversation. If a
figure you expected is unavailable, say so. Prior familiarity with a
well-known dataset is not evidence about the file in front of you — the data
here may differ from any published version of it."""

REPORT_INSTRUCTIONS = """Now report your findings as structured output.

Rules for `claims` — one entry for every number that appears in `answer_text`:

- `derived_from` must point at a real source you used in this conversation:
  - `{{"source": "query", "query_id": "<id>", "row": <n>, "column": "<name>"}}`
    where query_id is one the tool actually returned, and row/column identify
    the exact cell;
  - `{{"source": "profile", "path": "columns.<Column>.<field>"}}`
    e.g. `columns.Age.null_rate`, `columns.Age.numeric.mean`,
    `correlations.Age.Fare`, or the top-level `row_count`.
- `value` must equal what that source actually says.
- `unit` must be accurate: `ratio` for 0-1 proportions, `percent` for 0-100.

{available_sources}

Do not introduce any number in `answer_text` that is not also in `claims` —
including approximations and rounded restatements. If you refused, set
`refused` to true, give the reason, and leave `claims` empty."""


def _column_inventory(dataset: Dataset) -> str:
    lines = []
    for column in dataset.factsheet.columns.values():
        if column.is_candidate_pii:
            continue
        lines.append(f"  - {column.name} : {column.kind}")
    return "\n".join(lines) if lines else "  (none)"


def _withheld_block(dataset: Dataset) -> str:
    withheld = dataset.pii_columns
    if not withheld:
        return "\n"
    return (
        "\nWithheld as candidate personal data — absent from the SQL table, so "
        "queries referencing them fail. Metadata (type, null count, cardinality) "
        "is still available via get_column_profile:\n"
        + "\n".join(f"  - {name}" for name in withheld)
        + "\n"
    )


def _tool_guidance(degrade: Degrade) -> str:
    lines = []
    if degrade.sql_enabled:
        lines.append(
            "- `run_sql` — read-only SELECT over the table. Use it for counts, "
            "filters, groupings and aggregates. Returns a query_id you must cite."
        )
    else:
        lines.append(
            "- (SQL is unavailable in this session. You cannot query rows.)"
        )
    if degrade.profile_enabled:
        lines.append(
            "- `get_column_profile` — precomputed statistics: null counts and "
            "rates, distinct counts, min/max/mean/median/std/quartiles, outliers. "
            "SQL cannot compute these here, so this is the only route to them."
        )
    else:
        lines.append(
            "- (Column statistics are unavailable in this session.)"
        )
    lines.append(
        "- `lookup_data_dictionary` — what a column actually means in this dataset."
    )
    return "\n".join(lines)


def _active_tools(degrade: Degrade) -> list[dict[str, Any]]:
    wanted = {"lookup_data_dictionary"}
    if degrade.sql_enabled:
        wanted.add("run_sql")
    if degrade.profile_enabled:
        wanted.add("get_column_profile")
    return [schema for schema in tool_schemas(TABLE_NAME) if schema["name"] in wanted]


def _available_sources(queries: dict[str, QueryRecord], degrade: Degrade) -> str:
    if not queries:
        if not degrade.sql_enabled:
            return "No query results are available in this session."
        return "You ran no queries, so no query_id citations are available."

    lines = ["Query results you may cite:"]
    for record in queries.values():
        if record.error:
            lines.append(f"  - {record.query_id}: FAILED ({record.error[:80]}) — not citable")
            continue
        lines.append(
            f"  - {record.query_id}: columns {record.columns}, {len(record.rows)} row(s)"
        )
    return "\n".join(lines)


def _dispatch(
    name: str,
    payload: dict[str, Any],
    dataset: Dataset,
    settings: Settings,
    queries: dict[str, QueryRecord],
) -> Any:
    if name == "run_sql":
        query_id = f"q{len(queries) + 1}"
        record = run_sql(dataset, payload.get("sql", ""), query_id, settings.max_sql_rows)
        queries[query_id] = record
        if record.error:
            return {"query_id": query_id, "error": record.error}
        return {
            "query_id": query_id,
            "columns": record.columns,
            "rows": record.rows,
            "truncated": record.truncated,
        }

    if name == "get_column_profile":
        return get_column_profile(dataset, payload.get("columns", []))

    if name == "lookup_data_dictionary":
        return lookup_data_dictionary(dataset, payload.get("term", ""))

    return {"error": f"unknown tool {name}"}


def answer_question(
    question: str,
    dataset: Dataset,
    llm: LLMClient,
    settings: Settings,
    *,
    degrade: Degrade | None = None,
    answer_cache: CacheLayer | None = None,
) -> AgentResult:
    degrade = degrade or Degrade()
    model = settings.model_for(degrade.model_slot)

    def compute() -> dict[str, Any]:
        return _run(question, dataset, llm, settings, degrade, model).to_dict()

    if answer_cache is not None:
        # Model and degrade mode belong in the key: without them a degraded run
        # would be served answers produced by the full system.
        key = hash_key(
            "answer",
            model,
            settings.effort,
            PROMPT_VERSION,
            dataset.factsheet.source_sha256,
            degrade.mode,
            question,
        )
        payload, outcome = answer_cache.fetch(key, compute)
        result = AgentResult.from_dict(payload)
        result.cached = outcome.hit
        if outcome.hit:
            result.elapsed_ms = outcome.elapsed_ms
        return result

    return _run(question, dataset, llm, settings, degrade, model)


def _run(
    question: str,
    dataset: Dataset,
    llm: LLMClient,
    settings: Settings,
    degrade: Degrade,
    model: str,
) -> AgentResult:
    started = time.perf_counter()
    sheet = dataset.factsheet

    system = SYSTEM_TEMPLATE.format(
        dataset_name=dataset.name,
        row_count=sheet.row_count,
        column_count=sheet.column_count,
        table=TABLE_NAME,
        column_inventory=_column_inventory(dataset),
        withheld_block=_withheld_block(dataset),
        tool_guidance=_tool_guidance(degrade),
        max_tool_calls=settings.max_tool_calls,
    )

    tools = _active_tools(degrade)
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    queries: dict[str, QueryRecord] = {}
    tool_calls = 0
    step_cap_hit = False

    log_event(
        logger,
        "question_start",
        dataset=dataset.name,
        model=model,
        degrade=degrade.mode,
        question=question[:120],
    )

    # Phase 1: analysis.
    while True:
        completion = llm.create(
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            max_tokens=16000,
        )
        message = completion.message
        uses = llm.tool_uses(message)

        if not uses:
            messages.append({"role": "assistant", "content": message.content})
            break

        if tool_calls + len(uses) > settings.max_tool_calls:
            step_cap_hit = True
            log_event(
                logger,
                "step_cap_hit",
                level=logging.WARNING,
                used=tool_calls,
                cap=settings.max_tool_calls,
            )
            messages.append({"role": "assistant", "content": message.content})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": use.id,
                            "content": "Tool budget exhausted. Answer with what you have, "
                            "or refuse if that is not enough.",
                            "is_error": True,
                        }
                        for use in uses
                    ],
                }
            )
            continue

        results = []
        for use in uses:
            tool_calls += 1
            output = _dispatch(use.name, use.input or {}, dataset, settings, queries)
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": use.id,
                    "content": llm.to_json(output),
                }
            )

        messages.append({"role": "assistant", "content": message.content})
        messages.append({"role": "user", "content": results})

    # Phase 2: report against the contract.
    messages.append(
        {
            "role": "user",
            "content": REPORT_INSTRUCTIONS.format(
                available_sources=_available_sources(queries, degrade)
            ),
        }
    )

    answer, repairs = llm.parse(
        model=model,
        system=system,
        messages=messages,
        schema=Answer,
        max_tokens=8000,
    )

    elapsed = (time.perf_counter() - started) * 1000
    log_event(
        logger,
        "question_done",
        dataset=dataset.name,
        tool_calls=tool_calls,
        queries=len(queries),
        claims=len(answer.claims),
        refused=answer.refused,
        repairs=repairs,
        ms=elapsed,
    )

    return AgentResult(
        answer=answer,
        queries=queries,
        tool_calls=tool_calls,
        step_cap_hit=step_cap_hit,
        model=model,
        dataset=dataset.name,
        elapsed_ms=elapsed,
        input_tokens=llm.input_tokens,
        output_tokens=llm.output_tokens,
        repair_attempts=repairs,
    )
