import json
import random
from enum import Enum
from types import SimpleNamespace
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from genai_kit import LLMClient, Message, ScriptedProvider, ToolCall, Tracer
from genai_kit.accounting import BudgetExceeded, CostTracker, estimate_tokens
from genai_kit.grounding import (
    IDK,
    Passage,
    build_grounded_messages,
    check_citations,
    extractive_answer_handler,
)
from genai_kit.jsonutil import JSONExtractionError, extract_json
from genai_kit.providers import ProviderError, TransientLLMError, get_provider
from genai_kit.providers.openai_compat import OpenAICompatibleProvider, to_openai_message
from genai_kit.retrieval import (
    HashingEmbedder,
    Record,
    TfidfEmbedder,
    VectorStore,
    split_markdown_sections,
    tokenize,
)
from genai_kit.retry import RetryError, backoff_delays, call_with_retry
from genai_kit.structured import StructuredOutputError, generate_structured
from genai_kit.tools import ToolRegistry, function_schema
from genai_kit.types import Attachment, Usage

# --- retry -----------------------------------------------------------------


def test_backoff_is_exponential_and_capped():
    delays = backoff_delays(5, base_delay=1, max_delay=4, jitter=0, rng=random.Random(0))
    assert delays == [1, 2, 4, 4, 4]


def test_call_with_retry_recovers_then_gives_up():
    calls, slept = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError("slow")
        return "ok"

    assert call_with_retry(flaky, retries=3, sleep=slept.append) == "ok"
    assert len(slept) == 2

    with pytest.raises(RetryError) as info:
        call_with_retry(lambda: 1 / 0, retries=1, sleep=lambda _: None)
    assert info.value.attempts == 2


def test_non_retryable_errors_propagate_immediately():
    with pytest.raises(KeyError):
        call_with_retry(lambda: {}["x"], retry_on=(TimeoutError,), sleep=lambda _: None)


# --- provider and client ---------------------------------------------------


def test_scripted_provider_script_then_handler():
    provider = ScriptedProvider(["first"], handler=lambda msgs, tools: f"echo:{msgs[-1].content}")
    assert provider.complete([Message.user("a")]).text == "first"
    assert provider.complete([Message.user("b")]).text == "echo:b"
    assert len(provider.calls) == 2


def test_client_retries_transient_errors_and_tracks_cost():
    provider = ScriptedProvider([TransientLLMError("429"), "done"], model="gpt-4o-mini")
    client = LLMClient(provider, sleep=lambda _: None)
    assert client.ask("hello", system="be brief") == "done"
    assert client.cost.calls == 1 and client.cost.total_cost > 0
    assert [s.name for s in client.tracer.spans] == ["llm.chat"]


def test_budget_exceeded():
    tracker = CostTracker(max_tokens=10)
    with pytest.raises(BudgetExceeded):
        tracker.add("x", Usage(8, 8))


def test_stream_yields_pieces_and_records_usage():
    client = LLMClient(ScriptedProvider(default="one two three"))
    assert "".join(client.stream([Message.user("hi")])) == "one two three"
    assert client.cost.total_tokens > 0


def test_tracer_nesting_and_errors():
    tracer = Tracer()
    with tracer.span("outer"), pytest.raises(ValueError), tracer.span("inner"):
        raise ValueError("boom")
    inner = tracer.find("inner")[0]
    assert inner.parent_id == tracer.find("outer")[0].span_id
    assert inner.status == "error"
    assert "inner" in tracer.render()


def test_factory_defaults_to_offline_and_validates_kind():
    offline = ScriptedProvider(default="x")
    assert get_provider(offline, env={}) is offline
    with pytest.raises(ProviderError):
        get_provider(env={"GENAI_PROVIDER": "nope"})


def test_openai_compat_conversion_and_parsing():
    msg = Message.user("look", [Attachment("image/png", b"\x89PNG")])
    converted = to_openai_message(msg)
    assert converted["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        tc = SimpleNamespace(
            id="c1", function=SimpleNamespace(name="add", arguments=json.dumps({"a": 1}))
        )
        message = SimpleNamespace(content=None, tool_calls=[tc])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2),
            model="m",
        )

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = OpenAICompatibleProvider(fake, "m")
    out = provider.complete([Message.user("hi")], tools=[{"name": "add"}], json_mode=True)
    assert out.tool_calls == [ToolCall("c1", "add", {"a": 1})]
    assert captured["response_format"] == {"type": "json_object"}
    assert captured["tools"][0]["type"] == "function"


def test_message_round_trip():
    msg = Message.assistant("x", [ToolCall("1", "t", {"a": 1})])
    assert Message.from_dict(json.loads(json.dumps(msg.to_dict()))) == msg


# --- tools -----------------------------------------------------------------


class Unit(Enum):
    C = "c"
    F = "f"


def weather(city: str, days: int = 1, unit: Unit = Unit.C, tags: list[str] | None = None) -> dict:
    """Forecast for a city.

    Args:
        city: City name.
        days: Number of days
            to forecast.
    """
    return {"city": city, "days": days}


def test_function_schema_from_type_hints():
    schema = function_schema(weather)
    props = schema["parameters"]["properties"]
    assert schema["description"] == "Forecast for a city."
    assert schema["parameters"]["required"] == ["city"]
    assert props["days"] == {
        "type": "integer",
        "description": "Number of days to forecast.",
        "default": 1,
    }
    assert props["unit"]["enum"] == ["c", "f"] and props["unit"]["default"] == "c"
    assert props["tags"] == {"type": "array", "items": {"type": "string"}, "default": None}


def test_literal_schema():
    def f(mode: Literal["fast", "slow"]) -> str:
        return mode

    assert function_schema(f)["parameters"]["properties"]["mode"] == {
        "enum": ["fast", "slow"],
        "type": "string",
    }


def test_registry_validates_coerces_and_reports_errors():
    registry = ToolRegistry()
    registry.register(weather)

    @registry.register
    def explode() -> str:
        """Always fails."""
        raise RuntimeError("kaboom")

    ok = registry.call("weather", {"city": "Pune", "days": "3"})
    assert ok.ok and ok.value == {"city": "Pune", "days": 3}
    assert "missing required" in registry.call("weather", {}).content
    assert "unknown argument" in registry.call("weather", {"city": "x", "x": 1}).content
    assert "not one of" in registry.call("weather", {"city": "x", "unit": "k"}).content
    assert registry.call("explode", {}).error == "RuntimeError: kaboom"
    assert not registry.call("missing", {}).ok


# --- structured output -----------------------------------------------------


class Person(BaseModel):
    name: str
    age: int = Field(ge=0)


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": 2}\n```') == {"a": 2}
    assert extract_json('Result: {"a": 3} hope this helps') == {"a": 3}
    with pytest.raises(JSONExtractionError):
        extract_json("no json here")


def test_generate_structured_repairs_after_validation_error():
    provider = ScriptedProvider(['{"name": "Ana", "age": -1}', '{"name": "Ana", "age": 31}'])
    result = generate_structured(LLMClient(provider), Person, [Message.user("Ana, 31")])
    assert result.value == Person(name="Ana", age=31)
    assert result.attempts == 2
    assert "age" in provider.calls[1][-1].content  # error was fed back


def test_generate_structured_gives_up():
    provider = ScriptedProvider(default="not json")
    with pytest.raises(StructuredOutputError) as info:
        generate_structured(LLMClient(provider), Person, [Message.user("?")], max_attempts=2)
    assert len(info.value.failed_attempts) == 2


# --- retrieval and grounding -------------------------------------------------


def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("What are the refund policies for plans?") == ["refund", "policy", "plan"]


def test_hashing_embedder_similarity_is_sensible():
    emb = HashingEmbedder()
    q, near, far = emb.embed(["reset my password", "how to reset password", "export notes"])
    store = VectorStore()
    store.add(Record("near", "", near))
    store.add(Record("far", "", far))
    assert store.search(q, k=1)[0].record.id == "near"


def test_tfidf_requires_fit_and_ranks():
    with pytest.raises(RuntimeError):
        TfidfEmbedder().embed(["x"])
    emb = TfidfEmbedder().fit(["billing invoice refund", "sync devices offline"])
    a, b, q = emb.embed(["billing invoice refund", "sync devices offline", "refund"])
    store = VectorStore()
    store.add_many([Record("a", "", a, {"t": 1}), Record("b", "", b, {"t": 2})])
    assert store.search(q)[0].record.id == "a"
    assert store.search(q, where={"t": 2}) == []


def test_vector_store_persistence(tmp_path):
    store = VectorStore()
    store.add(Record("x", "hello", [1.0, 0.0], {"k": "v"}))
    store.save(tmp_path / "s.json")
    assert VectorStore.load(tmp_path / "s.json").records == store.records
    with pytest.raises(ValueError):
        store.add(Record("x", "dup", [0.0, 1.0]))


def test_split_markdown_sections_tracks_heading_path():
    text = "# Billing\nintro\n## Refunds\nrefund text\n## Invoices\ninvoice text\n# Other\nmore"
    sections = split_markdown_sections(text, "doc")
    assert [s.title for s in sections] == [
        "Billing",
        "Billing > Refunds",
        "Billing > Invoices",
        "Other",
    ]


def test_extractive_handler_cites_and_abstains():
    passages = [
        Passage("Refunds are issued within 14 days of purchase. Contact billing.", "Refunds"),
        Passage("Sync runs every five minutes.", "Sync"),
    ]
    answer = extractive_answer_handler(
        build_grounded_messages("When are refunds issued?", passages)
    )
    assert answer.startswith("Refunds are issued within 14 days") and "[1]" in answer
    assert check_citations(answer, 2) == ([1], [])
    unrelated = build_grounded_messages("Quantum chromodynamics?", passages)
    assert extractive_answer_handler(unrelated) == IDK


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd" * 10) == 10
