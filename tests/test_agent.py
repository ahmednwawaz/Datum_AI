"""Agent loop tests.

The model is replaced by a scripted stub, so the loop, the tool dispatch, the
step cap and the cache keys are exercised without an API key and without any
dependence on what a real model happens to reply.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from datum.agent import Degrade, _active_tools, answer_question
from datum.cache import CacheLayer, hash_key
from datum.contracts import Answer, Claim, QueryRef
from datum.llm import Completion


@dataclass
class _Use:
    id: str
    name: str
    input: dict
    type: str = "tool_use"


@dataclass
class _Message:
    content: list = field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: Any = None


class StubLLM:
    """Replays a scripted sequence of tool calls, then a fixed answer.

    Each element of ``turns`` is the list of (tool_name, tool_input) pairs the
    model "requests" on that turn; an empty list ends the analysis phase.
    """

    def __init__(self, turns: list[list[tuple[str, dict]]], answer: Answer):
        self.turns = list(turns)
        self.answer = answer
        self.input_tokens = 0
        self.output_tokens = 0
        self.create_calls = 0
        self.parse_calls = 0
        self.systems: list[str] = []
        self.tool_names: list[list[str]] = []
        self.parse_messages: list[dict] = []

    def create(self, *, model, system, messages, tools=None, max_tokens=8000, **_):
        self.create_calls += 1
        self.systems.append(system)
        self.tool_names.append([t["name"] for t in (tools or [])])
        spec = self.turns.pop(0) if self.turns else []
        content = [_Use(f"tu{i}", name, payload) for i, (name, payload) in enumerate(spec)]
        return Completion(_Message(content=content))

    def parse(self, *, model, system, messages, schema, max_tokens=8000, **_):
        self.parse_calls += 1
        self.parse_messages = messages
        return self.answer, 0

    @staticmethod
    def tool_uses(message):
        return [b for b in message.content if b.type == "tool_use"]

    @staticmethod
    def to_json(value):
        return json.dumps(value, default=str)

    @staticmethod
    def text_of(message):
        return ""


def simple_answer(text: str = "Done.") -> Answer:
    return Answer(answer_text=text, claims=[], columns_referenced=[], refused=False)


# --- the loop ---------------------------------------------------------------


def test_queries_are_executed_and_recorded_in_order(titanic, settings):
    llm = StubLLM(
        [
            [("run_sql", {"sql": "SELECT COUNT(*) n FROM data"})],
            [("run_sql", {"sql": "SELECT COUNT(*) n FROM data WHERE Sex='female'"})],
            [],
        ],
        simple_answer(),
    )
    result = answer_question("how many?", titanic, llm, settings)

    assert list(result.queries) == ["q1", "q2"]
    assert result.queries["q1"].cell(0, "n") == 891
    assert result.queries["q2"].cell(0, "n") == 314
    assert result.tool_calls == 2
    assert result.step_cap_hit is False
    assert llm.parse_calls == 1


def test_query_ids_are_issued_by_the_executor(titanic, settings):
    """Ids come from the loop, so a cited id either exists or it does not."""
    llm = StubLLM([[("run_sql", {"sql": "SELECT 1 AS n"})], []], simple_answer())
    result = answer_question("q", titanic, llm, settings)
    assert set(result.queries) == {"q1"}


def test_failed_query_is_recorded_and_the_loop_continues(titanic, settings):
    llm = StubLLM(
        [
            [("run_sql", {"sql": "SELECT nope FROM data"})],
            [("run_sql", {"sql": "SELECT COUNT(*) n FROM data"})],
            [],
        ],
        simple_answer(),
    )
    result = answer_question("q", titanic, llm, settings)
    assert result.queries["q1"].error is not None
    assert result.queries["q2"].error is None


def test_step_cap_stops_the_loop(titanic, settings):
    over_budget = [[("run_sql", {"sql": "SELECT 1 AS n"})] for _ in range(settings.max_tool_calls + 4)]
    llm = StubLLM(over_budget + [[]], simple_answer())
    result = answer_question("q", titanic, llm, settings)

    assert result.step_cap_hit is True
    assert result.tool_calls <= settings.max_tool_calls


def test_parallel_tool_calls_all_dispatch(titanic, settings):
    llm = StubLLM(
        [
            [
                ("run_sql", {"sql": "SELECT COUNT(*) n FROM data"}),
                ("get_column_profile", {"columns": ["Age"]}),
                ("lookup_data_dictionary", {"term": "Parch"}),
            ],
            [],
        ],
        simple_answer(),
    )
    result = answer_question("q", titanic, llm, settings)
    assert result.tool_calls == 3
    assert list(result.queries) == ["q1"]


def test_reporting_phase_receives_the_analysis_transcript(titanic, settings):
    llm = StubLLM([[("run_sql", {"sql": "SELECT COUNT(*) n FROM data"})], []], simple_answer())
    answer_question("how many rows?", titanic, llm, settings)

    rendered = json.dumps(llm.parse_messages, default=str)
    assert "how many rows?" in rendered
    assert "q1" in rendered


# --- prompt construction ----------------------------------------------------


def test_withheld_columns_are_not_offered_as_queryable(titanic, settings):
    llm = StubLLM([[]], simple_answer())
    answer_question("q", titanic, llm, settings)
    system = llm.systems[0]

    inventory = system.split("Queryable columns")[1].split("Withheld")[0]
    for column in titanic.pii_columns:
        assert f"- {column} :" not in inventory
    assert "- Age : numeric" in inventory


def test_withheld_columns_are_still_disclosed(titanic, settings):
    llm = StubLLM([[]], simple_answer())
    answer_question("q", titanic, llm, settings)
    assert "Name" in llm.systems[0].split("Withheld")[1]


# --- degrade modes ----------------------------------------------------------


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("none", {"run_sql", "get_column_profile", "lookup_data_dictionary"}),
        ("no-sql", {"get_column_profile", "lookup_data_dictionary"}),
        ("no-profile", {"run_sql", "lookup_data_dictionary"}),
        ("no-grounding", {"lookup_data_dictionary"}),
        ("model:tiny", {"run_sql", "get_column_profile", "lookup_data_dictionary"}),
    ],
)
def test_degrade_modes_remove_exactly_one_capability(mode, expected):
    assert {t["name"] for t in _active_tools(Degrade(mode))} == expected


def test_degraded_tools_are_withheld_from_the_model(titanic, settings):
    llm = StubLLM([[]], simple_answer())
    answer_question("q", titanic, llm, settings, degrade=Degrade("no-sql"))
    assert "run_sql" not in llm.tool_names[0]
    assert "SQL is unavailable" in llm.systems[0]


def test_tiny_mode_switches_model_without_changing_tools(titanic, settings):
    llm = StubLLM([[]], simple_answer())
    result = answer_question("q", titanic, llm, settings, degrade=Degrade("model:tiny"))
    assert result.model == settings.tiny_model
    assert "run_sql" in llm.tool_names[0]


def test_unknown_degrade_mode_is_rejected():
    with pytest.raises(ValueError):
        Degrade("no-such-mode")


# --- caching ----------------------------------------------------------------


def test_repeated_question_is_served_from_cache(titanic, settings, tmp_path):
    cache = CacheLayer(tmp_path, "answer")
    turns = [[("run_sql", {"sql": "SELECT COUNT(*) n FROM data"})], []]

    first = StubLLM(list(turns), simple_answer("first"))
    result_a = answer_question("q", titanic, first, settings, answer_cache=cache)

    second = StubLLM(list(turns), simple_answer("second"))
    result_b = answer_question("q", titanic, second, settings, answer_cache=cache)

    assert result_a.cached is False
    assert result_b.cached is True
    assert second.create_calls == 0, "a cache hit must not call the model"
    assert result_b.answer.answer_text == "first"
    assert result_b.queries["q1"].cell(0, "n") == 891
    cache.close()


def test_degraded_run_is_not_served_the_full_systems_answer(titanic, settings, tmp_path):
    """Without mode and model in the key, a degrade run would report the
    undegraded system's results."""
    cache = CacheLayer(tmp_path, "answer")

    full = StubLLM([[]], simple_answer("full system"))
    answer_question("q", titanic, full, settings, answer_cache=cache)

    degraded = StubLLM([[]], simple_answer("degraded"))
    result = answer_question("q", titanic, degraded, settings,
                             degrade=Degrade("no-sql"), answer_cache=cache)

    assert result.cached is False
    assert result.answer.answer_text == "degraded"
    cache.close()


def test_tiny_model_run_is_not_served_the_system_models_answer(titanic, settings, tmp_path):
    cache = CacheLayer(tmp_path, "answer")

    big = StubLLM([[]], simple_answer("from opus"))
    answer_question("q", titanic, big, settings, answer_cache=cache)

    tiny = StubLLM([[]], simple_answer("from haiku"))
    result = answer_question("q", titanic, tiny, settings,
                             degrade=Degrade("model:tiny"), answer_cache=cache)

    assert result.cached is False
    assert result.answer.answer_text == "from haiku"
    cache.close()


def test_a_different_dataset_is_a_different_cache_entry(titanic, variant, settings, tmp_path):
    cache = CacheLayer(tmp_path, "answer")

    a = StubLLM([[]], simple_answer("titanic"))
    answer_question("q", titanic, a, settings, answer_cache=cache)

    b = StubLLM([[]], simple_answer("variant"))
    result = answer_question("q", variant, b, settings, answer_cache=cache)

    assert result.cached is False
    assert result.answer.answer_text == "variant"
    cache.close()


def test_profile_cache_key_changes_with_the_profiler_version():
    """A changed profiler must not be served fact sheets from the old one."""
    assert hash_key("profile", "abc", "1.0.0") != hash_key("profile", "abc", "1.0.1")
    assert hash_key("profile", "abc", "1.0.0") == hash_key("profile", "abc", "1.0.0")


def test_hash_key_is_insensitive_to_mapping_order():
    assert hash_key({"a": 1, "b": 2}) == hash_key({"b": 2, "a": 1})


def test_round_trip_through_the_cache_preserves_claim_provenance(titanic, settings, tmp_path):
    cache = CacheLayer(tmp_path, "answer")
    answer = Answer(
        answer_text="891 rows.",
        claims=[Claim(text="rows", value=891, unit="count",
                      derived_from=QueryRef(source="query", query_id="q1", row=0, column="n"))],
    )
    turns = [[("run_sql", {"sql": "SELECT COUNT(*) n FROM data"})], []]

    answer_question("q", titanic, StubLLM(list(turns), answer), settings, answer_cache=cache)
    restored = answer_question("q", titanic, StubLLM(list(turns), answer), settings, answer_cache=cache)

    assert restored.cached is True
    claim = restored.answer.claims[0]
    assert claim.derived_from.source == "query"
    assert restored.queries[claim.derived_from.query_id].cell(0, "n") == 891
    cache.close()
