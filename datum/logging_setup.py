"""Structured logging, tagged with a per-run identifier.

Every line carries a run_id so that one question's trace can be recovered from
an interleaved log.
"""

from __future__ import annotations

import logging
import sys
import uuid
from contextvars import ContextVar

_run_id: ContextVar[str] = ContextVar("run_id", default="-")


class _RunIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = _run_id.get()
        return True


def new_run_id() -> str:
    run_id = uuid.uuid4().hex[:8]
    _run_id.set(run_id)
    return run_id


def current_run_id() -> str:
    return _run_id.get()


def setup_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s %(levelname)-7s run=%(run_id)s %(name)-18s %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    handler.addFilter(_RunIdFilter())
    root.addHandler(handler)

    # These log one line per HTTP request; useful only when chasing retries.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("anthropic").setLevel(logging.WARNING)


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields: object) -> None:
    """Emit one greppable `event=... key=value` line."""
    parts = [f"event={event}"]
    for key, value in fields.items():
        if isinstance(value, float):
            value = f"{value:.1f}"
        text = str(value)
        if " " in text:
            text = f'"{text}"'
        parts.append(f"{key}={text}")
    logger.log(level, " ".join(parts))
