"""Dataset loading: fact sheet, SQLite view, and data dictionary.

Profiling dominates load time and is cached; the in-memory SQLite database is
rebuilt on each load, which is cheap.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .cache import CacheLayer, hash_key
from .config import ROOT
from .factsheet import PROFILER_VERSION, FactSheet
from .logging_setup import log_event
from .profiler import profile_frame, sha256_file

logger = logging.getLogger("datum.dataset")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DICT_DIR = DATA_DIR / "dictionaries"

# Fixed table name, stated in the system prompt so it never has to be guessed.
TABLE_NAME = "data"


class DatasetError(RuntimeError):
    pass


@dataclass
class Dataset:
    name: str
    path: Path
    frame: pd.DataFrame
    factsheet: FactSheet
    dictionary: str
    connection: sqlite3.Connection

    @property
    def pii_columns(self) -> list[str]:
        return self.factsheet.pii_columns

    def close(self) -> None:
        self.connection.close()


def available_datasets() -> list[str]:
    return sorted(p.stem for p in RAW_DIR.glob("*.csv"))


def _load_dictionary(name: str) -> str:
    path = DICT_DIR / f"{name}.md"
    if not path.exists():
        raise DatasetError(
            f"No data dictionary for '{name}'. Expected {path.relative_to(ROOT)}."
        )
    return path.read_text(encoding="utf-8")


def _build_sqlite(frame: pd.DataFrame, pii_columns: list[str]) -> sqlite3.Connection:
    """Load the frame into an in-memory SQLite database, then lock it down.

    Candidate-PII columns are not loaded, so no query can return them however
    it is written. ``PRAGMA query_only`` additionally makes the engine reject
    writes. Metadata for excluded columns remains available via the fact sheet.
    """
    visible = [c for c in frame.columns if str(c) not in set(pii_columns)]
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    frame[visible].to_sql(TABLE_NAME, connection, index=False, if_exists="replace")
    connection.execute("PRAGMA query_only = ON")
    connection.row_factory = sqlite3.Row
    return connection


def load_dataset(name: str, profile_cache: CacheLayer | None = None) -> Dataset:
    path = RAW_DIR / f"{name}.csv"
    if not path.exists():
        raise DatasetError(
            f"Unknown dataset '{name}'. Available: {', '.join(available_datasets()) or 'none'}.\n"
            "Run `python scripts/prepare_data.py` if the data directory is empty."
        )

    digest = sha256_file(path)
    # low_memory=False keeps dtype inference consistent across chunks, which
    # matters for the mixed-type columns in the 311 extract.
    frame = pd.read_csv(path, low_memory=False)

    def compute() -> dict:
        return profile_frame(frame, source_sha256=digest, source_name=path.name).model_dump()

    if profile_cache is not None:
        key = hash_key("profile", digest, PROFILER_VERSION)
        payload, outcome = profile_cache.fetch(key, compute)
        log_event(
            logger,
            "profile_loaded",
            dataset=name,
            cached=outcome.hit,
            ms=outcome.elapsed_ms,
            rows=frame.shape[0],
            cols=frame.shape[1],
        )
    else:
        payload = compute()

    factsheet = FactSheet.model_validate(payload)
    if factsheet.pii_columns:
        log_event(
            logger,
            "pii_columns_excluded",
            dataset=name,
            count=len(factsheet.pii_columns),
            columns=",".join(factsheet.pii_columns),
        )

    return Dataset(
        name=name,
        path=path,
        frame=frame,
        factsheet=factsheet,
        dictionary=_load_dictionary(name),
        connection=_build_sqlite(frame, factsheet.pii_columns),
    )
