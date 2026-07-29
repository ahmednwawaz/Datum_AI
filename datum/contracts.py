"""The answer contract exchanged between the agent and the harness.

The model emits prose plus a list of claims, each carrying provenance. Query
records are supplied by the executor rather than the model, so a cited query id
either exists or it does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field

Unit = Literal["ratio", "percent", "count", "currency", "years", "other"]


class ProfileRef(BaseModel):
    """A claim taken from the precomputed fact sheet."""

    source: Literal["profile"]
    path: str = Field(description="Dotted fact sheet path, e.g. columns.Age.null_rate")

    model_config = {"extra": "forbid"}


class QueryRef(BaseModel):
    """A claim taken from a specific cell of a specific query result."""

    source: Literal["query"]
    query_id: str = Field(description="The query_id returned by run_sql")
    row: int = Field(default=0, description="Zero-based row index in that result")
    column: str = Field(description="Result column name")

    model_config = {"extra": "forbid"}


Provenance = Annotated[Union[ProfileRef, QueryRef], Field(discriminator="source")]


class Claim(BaseModel):
    text: str = Field(description="What this number means, in a few words")
    value: float
    unit: Unit  # required: 0.384 and 38.4 are indistinguishable without it
    derived_from: Provenance

    model_config = {"extra": "forbid"}


class Answer(BaseModel):
    answer_text: str = Field(description="The answer, in prose, for the user")
    claims: list[Claim] = Field(
        default_factory=list,
        description="Every numeric assertion made in answer_text, with provenance",
    )
    columns_referenced: list[str] = Field(default_factory=list)
    refused: bool = Field(
        default=False,
        description="True if the question cannot be answered from this data",
    )
    refusal_reason: str | None = None

    model_config = {"extra": "forbid"}


@dataclass
class QueryRecord:
    """A query that executed, with the rows it returned."""

    query_id: str
    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    truncated: bool = False
    error: str | None = None

    def cell(self, row: int, column: str) -> Any:
        if self.error is not None:
            raise KeyError(f"{self.query_id} failed")
        if not (0 <= row < len(self.rows)):
            raise KeyError(f"{self.query_id} has no row {row}")
        if column not in self.rows[row]:
            raise KeyError(f"{self.query_id} has no column {column!r}")
        return self.rows[row][column]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "sql": self.sql,
            "columns": self.columns,
            "rows": self.rows,
            "truncated": self.truncated,
            "error": self.error,
        }


@dataclass
class AgentResult:
    answer: Answer
    queries: dict[str, QueryRecord] = field(default_factory=dict)
    tool_calls: int = 0
    step_cap_hit: bool = False
    model: str = ""
    dataset: str = ""
    elapsed_ms: float = 0.0
    cached: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    repair_attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer.model_dump(),
            "queries": {k: v.to_dict() for k, v in self.queries.items()},
            "tool_calls": self.tool_calls,
            "step_cap_hit": self.step_cap_hit,
            "model": self.model,
            "dataset": self.dataset,
            "elapsed_ms": self.elapsed_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "repair_attempts": self.repair_attempts,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AgentResult":
        queries = {
            k: QueryRecord(
                query_id=v["query_id"],
                sql=v["sql"],
                columns=v["columns"],
                rows=v["rows"],
                truncated=v.get("truncated", False),
                error=v.get("error"),
            )
            for k, v in payload.get("queries", {}).items()
        }
        return cls(
            answer=Answer.model_validate(payload["answer"]),
            queries=queries,
            tool_calls=payload.get("tool_calls", 0),
            step_cap_hit=payload.get("step_cap_hit", False),
            model=payload.get("model", ""),
            dataset=payload.get("dataset", ""),
            elapsed_ms=payload.get("elapsed_ms", 0.0),
            input_tokens=payload.get("input_tokens", 0),
            output_tokens=payload.get("output_tokens", 0),
            repair_attempts=payload.get("repair_attempts", 0),
        )
