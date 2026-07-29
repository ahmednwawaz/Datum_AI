"""The agent's tools and the guards around them.

Three tools: SQL for slice-and-aggregate, the fact sheet for distributional
statistics, and the data dictionary for column semantics.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from .contracts import QueryRecord
from .dataset import TABLE_NAME, Dataset
from .logging_setup import log_event

logger = logging.getLogger("datum.tools")

# Statement-level guard; the outermost of three controls. See ARCHITECTURE.md.
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|"
    r"vacuum|reindex|pragma|begin|commit|rollback)\b",
    re.IGNORECASE,
)
_ALLOWED_START = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)

_STOPWORDS = {
    "the", "a", "an", "of", "in", "is", "are", "was", "were", "for", "to",
    "and", "or", "what", "which", "how", "many", "much", "does", "do", "did",
    "on", "by", "with", "that", "this", "it", "as", "be", "from", "at",
}


class SQLGuardError(ValueError):
    """Raised when a query is rejected before it reaches the database."""


def validate_sql(sql: str) -> str:
    text = sql.strip().rstrip(";").strip()
    if not text:
        raise SQLGuardError("empty query")
    if ";" in text:
        raise SQLGuardError("only a single statement is allowed")
    if not _ALLOWED_START.match(text):
        raise SQLGuardError("only SELECT (or WITH ... SELECT) queries are allowed")
    match = _FORBIDDEN.search(text)
    if match:
        raise SQLGuardError(f"disallowed keyword: {match.group(0).upper()}")
    return text


def _coerce(value: Any) -> Any:
    """SQLite returns bytes for BLOBs; keep results JSON-serialisable."""
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    return value


def run_sql(dataset: Dataset, sql: str, query_id: str, max_rows: int) -> QueryRecord:
    """Execute one read-only SELECT and record what came back.

    Errors populate the record's ``error`` field instead of raising, so the
    model can see the failure and correct it within the loop.
    """
    try:
        text = validate_sql(sql)
    except SQLGuardError as exc:
        log_event(logger, "sql_rejected", query_id=query_id, reason=str(exc))
        return QueryRecord(query_id, sql, [], [], error=f"rejected: {exc}")

    try:
        cursor = dataset.connection.execute(text)
        fetched = cursor.fetchmany(max_rows + 1)
        columns = [d[0] for d in cursor.description] if cursor.description else []
    except Exception as exc:  # sqlite3 raises several unrelated types
        log_event(logger, "sql_error", query_id=query_id, error=str(exc))
        hint = ""
        if "no such column" in str(exc).lower() and dataset.pii_columns:
            hint = (
                f" Columns withheld as personal data are not queryable: "
                f"{', '.join(dataset.pii_columns)}."
            )
        return QueryRecord(query_id, text, [], [], error=f"{exc}.{hint}")

    truncated = len(fetched) > max_rows
    rows = [{k: _coerce(r[k]) for k in columns} for r in fetched[:max_rows]]

    log_event(
        logger,
        "sql_ok",
        query_id=query_id,
        rows=len(rows),
        truncated=truncated,
        sql=text[:160],
    )
    return QueryRecord(query_id, text, columns, rows, truncated=truncated)


def get_column_profile(dataset: Dataset, columns: list[str]) -> dict[str, Any]:
    """Return precomputed statistics for the named columns.

    The only route to distributional facts (correlation, null rate,
    cardinality, quartiles) and to metadata for withheld columns.
    """
    sheet = dataset.factsheet
    out: dict[str, Any] = {}
    unknown: list[str] = []

    for name in columns:
        profile = sheet.columns.get(name)
        if profile is None:
            unknown.append(name)
            continue
        payload = profile.model_dump(exclude_none=True)
        if profile.is_candidate_pii:
            payload["note"] = (
                "Withheld as candidate personal data: sample values are not "
                "recorded and the column is absent from the SQL table. "
                "Metadata above is available; row-level values are not."
            )
        out[name] = payload

    result: dict[str, Any] = {"columns": out}
    if unknown:
        result["unknown_columns"] = unknown
        result["available_columns"] = list(sheet.columns)
    return result


# --- lexical retrieval over the data dictionary -----------------------------
# Term-overlap scoring rather than embeddings; see ARCHITECTURE.md for the
# trade-off and the point at which it stops scaling.


def _tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"[^A-Za-z0-9]+", text.lower()) if t and t not in _STOPWORDS]


def _split_blocks(doc: str) -> list[tuple[str, str]]:
    """Split the dictionary into (heading, body) retrieval units: one per
    bullet entry, one per run of prose under a heading."""
    blocks: list[tuple[str, str]] = []
    current_heading = ""
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            body = "\n".join(buffer).strip()
            if body:
                blocks.append((current_heading, body))
            buffer.clear()

    for line in doc.splitlines():
        if line.startswith("#"):
            flush()
            current_heading = line.lstrip("#").strip()
        elif line.startswith("- "):
            flush()
            buffer.append(line)
        elif line.startswith("  ") and buffer:
            buffer.append(line)  # continuation of the current bullet
        else:
            if buffer and buffer[0].startswith("- "):
                flush()
            buffer.append(line)
    flush()
    return blocks


def lookup_data_dictionary(dataset: Dataset, term: str, limit: int = 6) -> dict[str, Any]:
    blocks = _split_blocks(dataset.dictionary)
    query_tokens = _tokenize(term)
    if not query_tokens:
        return {"matches": [], "hint": "supply a column name or a phrase to look up"}

    scored: list[tuple[float, str]] = []
    for heading, body in blocks:
        body_tokens = set(_tokenize(body))
        # A bullet's bolded lead is the column name; weight it above prose.
        name_match = re.match(r"-\s+\*\*(.+?)\*\*", body)
        names = set(_tokenize(name_match.group(1))) if name_match else set()

        score = 0.0
        for token in query_tokens:
            if token in names:
                score += 5.0
            elif any(token in n for n in names):
                score += 2.0
            elif token in body_tokens:
                score += 1.0
        if score > 0:
            scored.append((score, f"{heading}: {body}" if heading else body))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    matches = [text for _, text in scored[:limit]]

    log_event(logger, "dictionary_lookup", term=term[:60], matches=len(matches))

    if not matches:
        return {
            "matches": [],
            "hint": "no entry matched; column names in this dataset are: "
            + ", ".join(dataset.factsheet.columns),
        }
    return {"matches": matches}


def tool_schemas(table: str = TABLE_NAME) -> list[dict[str, Any]]:
    """Tool definitions sent to the model.

    Descriptions state when to call each tool, not only what it does.
    """
    return [
        {
            "name": "run_sql",
            "description": (
                f"Run one read-only SQL SELECT against the table `{table}` and get "
                "the rows back. Call this whenever the answer needs counting, "
                "filtering, grouping, or aggregating actual rows. Single statement "
                "only; SELECT or WITH. The response includes a query_id which you "
                "must cite as provenance for any number you take from the result."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": f"A single SELECT statement over `{table}`.",
                    }
                },
                "required": ["sql"],
            },
        },
        {
            "name": "get_column_profile",
            "description": (
                "Get precomputed statistics for one or more columns: dtype, null "
                "count and rate, distinct count, min/max/mean/median/std/quartiles, "
                "outlier count. Call this for distributional facts, data-quality "
                "questions, or anything about missingness — SQL cannot compute "
                "these here. Also the only way to learn about columns withheld as "
                "personal data."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Exact column names.",
                    }
                },
                "required": ["columns"],
            },
        },
        {
            "name": "lookup_data_dictionary",
            "description": (
                "Look up what a column actually means in this dataset. Call this "
                "before interpreting any column whose meaning is not obvious from "
                "its name, and whenever the question uses domain wording that must "
                "be mapped onto columns. Column names can be misleading; the "
                "dictionary is authoritative."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "term": {
                        "type": "string",
                        "description": "A column name or phrase to look up.",
                    }
                },
                "required": ["term"],
            },
        },
    ]
