"""Configuration and secrets.

Credentials come from the environment or a gitignored .env file. A missing key
fails at startup rather than as a 401 partway through an evaluation run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

# Three model slots: the agent, the degrade target, and the judge.
DEFAULT_SYSTEM_MODEL = "claude-opus-5"
DEFAULT_TINY_MODEL = "claude-haiku-4-5"
DEFAULT_JUDGE_MODEL = "claude-sonnet-5"


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    api_key: str
    system_model: str
    tiny_model: str
    judge_model: str
    effort: str
    cache_dir: Path
    log_level: str
    max_tool_calls: int
    max_sql_rows: int

    def model_for(self, slot: str) -> str:
        match slot:
            case "system":
                return self.system_model
            case "tiny":
                return self.tiny_model
            case "judge":
                return self.judge_model
        raise ConfigError(f"unknown model slot: {slot}")


def load_settings(*, require_api_key: bool = True) -> Settings:
    load_dotenv(ROOT / ".env")

    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if require_api_key and not api_key:
        raise ConfigError(
            "ANTHROPIC_API_KEY is not set.\n"
            "  cp .env.example .env   (then paste your key into .env)\n"
            ".env is gitignored and must never be committed."
        )

    cache_dir = Path(os.getenv("DATUM_CACHE_DIR", ROOT / ".datum_cache"))

    return Settings(
        api_key=api_key,
        system_model=os.getenv("DATUM_SYSTEM_MODEL", DEFAULT_SYSTEM_MODEL),
        tiny_model=os.getenv("DATUM_TINY_MODEL", DEFAULT_TINY_MODEL),
        judge_model=os.getenv("DATUM_JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
        # These models reject temperature/top_p/top_k, so effort is the only
        # available determinism and cost control.
        effort=os.getenv("DATUM_EFFORT", "low"),
        cache_dir=cache_dir,
        log_level=os.getenv("DATUM_LOG_LEVEL", "INFO").upper(),
        max_tool_calls=int(os.getenv("DATUM_MAX_TOOL_CALLS", "5")),
        max_sql_rows=int(os.getenv("DATUM_MAX_SQL_ROWS", "200")),
    )
