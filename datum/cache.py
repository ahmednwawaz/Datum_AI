"""Disk-backed caching, instrumented at the call site.

Access timings are recorded on every fetch so cold and warm costs can be
reported as measurements rather than assertions. Key composition is the part
that needs care; see ARCHITECTURE.md.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from diskcache import Cache

from .logging_setup import log_event

logger = logging.getLogger("datum.cache")


def hash_key(*parts: Any) -> str:
    """Stable hash over the given parts.

    Mappings are serialised with sorted keys so that key ordering cannot
    produce two different hashes for the same logical request.
    """
    payload = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class CacheOutcome:
    hit: bool
    elapsed_ms: float
    key: str


@dataclass
class CacheStats:
    """Aggregated hit and miss timings for one namespace."""

    hits: int = 0
    misses: int = 0
    hit_ms: list[float] = field(default_factory=list)
    miss_ms: list[float] = field(default_factory=list)

    def record(self, outcome: CacheOutcome) -> None:
        if outcome.hit:
            self.hits += 1
            self.hit_ms.append(outcome.elapsed_ms)
        else:
            self.misses += 1
            self.miss_ms.append(outcome.elapsed_ms)

    @staticmethod
    def _mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    def summary(self) -> dict[str, Any]:
        cold = self._mean(self.miss_ms)
        warm = self._mean(self.hit_ms)
        speedup = (cold / warm) if (cold and warm and warm > 0) else None
        return {
            "hits": self.hits,
            "misses": self.misses,
            "mean_cold_ms": round(cold, 1) if cold is not None else None,
            "mean_warm_ms": round(warm, 2) if warm is not None else None,
            "speedup_x": round(speedup, 1) if speedup is not None else None,
        }


class CacheLayer:
    """One namespaced cache.

    Values are stored as JSON rather than pickles: entries stay readable on
    disk and survive changes to the dataclasses that produced them.
    """

    def __init__(self, root: Path, namespace: str, *, enabled: bool = True) -> None:
        self.namespace = namespace
        self.enabled = enabled
        self.stats = CacheStats()
        self._cache = Cache(str(Path(root) / namespace)) if enabled else None

    def fetch(self, key: str, compute: Callable[[], Any]) -> tuple[Any, CacheOutcome]:
        started = perf_counter()

        if self._cache is not None:
            raw = self._cache.get(key)
            if raw is not None:
                outcome = CacheOutcome(True, (perf_counter() - started) * 1000, key)
                self.stats.record(outcome)
                log_event(
                    logger,
                    "cache_hit",
                    level=logging.DEBUG,
                    namespace=self.namespace,
                    key=key[:12],
                    ms=outcome.elapsed_ms,
                )
                return json.loads(raw), outcome

        value = compute()

        if self._cache is not None:
            self._cache.set(key, json.dumps(value, default=str))

        outcome = CacheOutcome(False, (perf_counter() - started) * 1000, key)
        self.stats.record(outcome)
        log_event(
            logger,
            "cache_miss",
            namespace=self.namespace,
            key=key[:12],
            ms=outcome.elapsed_ms,
        )
        return value, outcome

    def close(self) -> None:
        if self._cache is not None:
            self._cache.close()
