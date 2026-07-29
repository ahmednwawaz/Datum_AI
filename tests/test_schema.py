"""Tests for the structured-output schema conversion.

The API's schema validator accepts a restricted subset of JSON Schema. These
assert the constraints it enforces, each of which has produced a 400 in
practice or would if violated.
"""

from __future__ import annotations

import json

from pydantic import BaseModel

import pytest

from datum.contracts import Answer
from datum.llm import supports_effort, to_strict_schema
from eval.judge import JudgeVerdict


@pytest.mark.parametrize(
    "model,expected",
    [
        ("claude-opus-5", True),
        ("claude-sonnet-5", True),
        ("claude-opus-4-8", True),
        ("claude-sonnet-4-6", True),
        # The degrade target rejects output_config.effort outright, so a
        # request built for the system model cannot be reused unaltered.
        ("claude-haiku-4-5", False),
        ("claude-haiku-4-5-20251001", False),
        ("claude-sonnet-4-5", False),
    ],
)
def test_effort_support_is_detected_per_model(model, expected):
    assert supports_effort(model) is expected


def walk(node, seen=None):
    """Yield every dict in a nested schema."""
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from walk(item)


def test_discriminated_union_uses_anyof_not_oneof():
    """The validator rejects oneOf, which pydantic emits for tagged unions."""
    schema = to_strict_schema(Answer)
    rendered = json.dumps(schema)
    assert "oneOf" not in rendered
    assert "anyOf" in rendered


def test_every_object_forbids_extra_properties_and_requires_all_fields():
    for node in walk(to_strict_schema(Answer)):
        if node.get("type") == "object" and "properties" in node:
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])


def test_unsupported_keywords_are_stripped():
    rendered = json.dumps(to_strict_schema(Answer))
    for keyword in ("default", "discriminator", "title", "minimum", "maximum"):
        assert f'"{keyword}"' not in rendered


def test_conversion_preserves_the_fields_the_contract_needs():
    schema = to_strict_schema(Answer)
    assert set(schema["required"]) == {
        "answer_text", "claims", "columns_referenced", "refused", "refusal_reason",
    }
    claim = schema["$defs"]["Claim"]
    assert set(claim["required"]) == {"text", "value", "unit", "derived_from"}


def test_constrained_fields_survive_as_plain_types():
    """JudgeVerdict.score is ge=1/le=5; the bounds are stripped but the field
    must still be present and typed."""
    schema = to_strict_schema(JudgeVerdict)
    assert schema["properties"]["score"]["type"] == "integer"
    assert "minimum" not in schema["properties"]["score"]


def test_nested_models_are_converted_too():
    class Inner(BaseModel):
        a: int = 1

    class Outer(BaseModel):
        inner: Inner
        note: str = "x"

    schema = to_strict_schema(Outer)
    inner = schema["$defs"]["Inner"]
    assert inner["additionalProperties"] is False
    assert inner["required"] == ["a"]
    assert '"default"' not in json.dumps(schema)
