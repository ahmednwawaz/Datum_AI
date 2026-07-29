"""Anthropic client wrapper: retries, structured output, token accounting.

Transport failures are retried by the SDK; schema-validation failures are
retried here with a repair prompt. A provider-side refusal raises
:class:`RefusalError` and is never conflated with an analyst refusal, which is
an ordinary successful answer. See ARCHITECTURE.md for the reasoning.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Iterable, Type, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from .config import Settings
from .logging_setup import log_event

logger = logging.getLogger("datum.llm")

T = TypeVar("T", bound=BaseModel)

# Model families that reject output_config.effort. The parameter is not
# universal, so a request built for the system model cannot be sent unaltered
# to the smaller degrade target.
_NO_EFFORT_SUPPORT = ("haiku", "sonnet-4-5", "claude-3", "claude-2")


def supports_effort(model: str) -> bool:
    name = model.lower()
    return not any(token in name for token in _NO_EFFORT_SUPPORT)


# Keywords pydantic emits that the structured-output schema validator rejects.
_UNSUPPORTED_SCHEMA_KEYS = {
    "default", "discriminator", "title", "examples", "minimum", "maximum",
    "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength",
    "maxLength", "pattern", "minItems", "maxItems", "uniqueItems", "format",
}


class RefusalError(RuntimeError):
    """The model's safety classifiers declined the request (HTTP 200)."""


class ContractError(RuntimeError):
    """The model returned text that never satisfied the answer contract."""


@dataclass
class Completion:
    message: Any
    input_tokens: int = 0
    output_tokens: int = 0


def to_strict_schema(model: Type[BaseModel]) -> dict[str, Any]:
    """Convert a pydantic model to a schema the API will accept.

    Every object gains ``additionalProperties: false`` and lists all of its
    properties as required; unsupported keywords are stripped. Discriminated
    unions are rewritten from ``oneOf`` to ``anyOf``, which is the only union
    form the schema validator accepts.
    """

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(item) for item in node]
        if not isinstance(node, dict):
            return node

        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in _UNSUPPORTED_SCHEMA_KEYS:
                continue
            out["anyOf" if key == "oneOf" else key] = walk(value)

        if out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
            out["required"] = list(out["properties"].keys())
        return out

    return walk(model.model_json_schema())


class LLMClient:
    def __init__(self, settings: Settings, *, max_retries: int = 3) -> None:
        self.settings = settings
        # Set explicitly rather than left at the SDK default of 2.
        self.max_retries = max_retries
        self._client = anthropic.Anthropic(
            api_key=settings.api_key,
            max_retries=max_retries,
        )
        self.input_tokens = 0
        self.output_tokens = 0

    # -- raw calls ---------------------------------------------------------

    def create(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: Iterable[dict[str, Any]] | None = None,
        max_tokens: int = 8000,
        response_schema: Type[BaseModel] | None = None,
        effort: str | None = None,
    ) -> Completion:
        params: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
        }

        output_config: dict[str, Any] = {}
        if supports_effort(model):
            output_config["effort"] = effort or self.settings.effort
        if response_schema is not None:
            output_config["format"] = {
                "type": "json_schema",
                "schema": to_strict_schema(response_schema),
            }
        if output_config:
            params["output_config"] = output_config

        if tools:
            params["tools"] = list(tools)

        started = time.perf_counter()
        message = self._client.messages.create(**params)
        elapsed = (time.perf_counter() - started) * 1000

        usage = getattr(message, "usage", None)
        in_tok = int(getattr(usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(usage, "output_tokens", 0) or 0)
        self.input_tokens += in_tok
        self.output_tokens += out_tok

        log_event(
            logger,
            "model_call",
            model=model,
            ms=elapsed,
            stop=getattr(message, "stop_reason", "?"),
            in_tok=in_tok,
            out_tok=out_tok,
            tools=bool(tools),
            schema=response_schema.__name__ if response_schema else "-",
        )

        if getattr(message, "stop_reason", None) == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None)
            log_event(logger, "model_refusal", level=logging.WARNING, category=category)
            raise RefusalError(
                f"Model safety classifiers declined the request (category={category}). "
                "This is a provider-side refusal, not an analyst refusal."
            )

        return Completion(message, in_tok, out_tok)

    # -- structured output with repair retry -------------------------------

    def parse(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        schema: Type[T],
        max_tokens: int = 8000,
        max_repair_attempts: int = 2,
        effort: str | None = None,
    ) -> tuple[T, int]:
        """Return a schema-valid object, repairing malformed output if needed.

        Returns the object and the number of repair attempts used.
        """
        conversation = list(messages)
        last_error = ""

        for attempt in range(max_repair_attempts + 1):
            completion = self.create(
                model=model,
                system=system,
                messages=conversation,
                max_tokens=max_tokens,
                response_schema=schema,
                effort=effort,
            )

            text = "".join(
                block.text for block in completion.message.content if block.type == "text"
            ).strip()

            try:
                return schema.model_validate_json(text), attempt
            except ValidationError as exc:
                last_error = str(exc)[:900]
                log_event(
                    logger,
                    "contract_violation",
                    level=logging.WARNING,
                    attempt=attempt + 1,
                    model=model,
                    error=last_error[:160],
                )

            if attempt < max_repair_attempts:
                conversation = conversation + [
                    {"role": "assistant", "content": text or "(empty)"},
                    {
                        "role": "user",
                        "content": (
                            "That response did not satisfy the required schema. "
                            f"Validation errors:\n{last_error}\n\n"
                            "Return corrected JSON matching the schema exactly. "
                            "Do not change any factual value — only fix the structure."
                        ),
                    },
                ]
                time.sleep(2**attempt)  # 1s, 2s

        raise ContractError(
            f"Model failed to satisfy {schema.__name__} after "
            f"{max_repair_attempts + 1} attempts. Last error: {last_error}"
        )

    @staticmethod
    def text_of(message: Any) -> str:
        return "".join(b.text for b in message.content if b.type == "text").strip()

    @staticmethod
    def tool_uses(message: Any) -> list[Any]:
        return [b for b in message.content if b.type == "tool_use"]

    @staticmethod
    def to_json(value: Any) -> str:
        return json.dumps(value, default=str, ensure_ascii=False)
