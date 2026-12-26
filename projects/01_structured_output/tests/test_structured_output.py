import pytest
from pydantic import ValidationError
from structured_output.mock_llm import triage
from structured_output.models import Category, Priority, TicketTriage
from structured_output.strategies import MESSY_OUTPUTS, compare, tolerant

from genai_kit import LLMClient, Message, ScriptedProvider
from genai_kit.structured import generate_structured


def test_model_normalises_enum_case_and_whitespace():
    t = TicketTriage(category="Billing", priority=" HIGH ", summary="a\n  b c d", sentiment=0)
    assert (t.category, t.priority, t.summary) == (Category.BILLING, Priority.HIGH, "a b c d")


def test_model_rejects_extra_fields_and_bad_ranges():
    with pytest.raises(ValidationError):
        TicketTriage(category="billing", priority="low", summary="hello", sentiment=2)
    with pytest.raises(ValidationError):
        TicketTriage(category="billing", priority="low", summary="hello", sentiment=0, mood="sad")


@pytest.mark.parametrize(
    ("ticket", "category", "priority"),
    [
        ("I was charged twice for March.", "billing", "high"),
        ("Cannot sign in, password reset is broken", "account", "high"),
        ("Sync crashes the app. Urgent!", "technical", "urgent"),
        ("I love the app, suggest adding tags", "feedback", "low"),
    ],
)
def test_scripted_triage_rules(ticket, category, priority):
    result = TicketTriage.model_validate(triage(ticket))
    assert (result.category.value, result.priority.value) == (category, priority)


def test_repair_loop_feeds_errors_back():
    provider = ScriptedProvider(['{"category": "billing"}', '{"category": "nope"}'])
    provider.handler = lambda msgs, tools: (
        '{"category":"billing","priority":"low","summary":"Fixed reply","sentiment":0}'
    )
    result = generate_structured(LLMClient(provider), TicketTriage, [Message.user("x")])
    assert result.attempts == 3
    assert "priority" in result.failed_attempts[0].error
    assert "category" in result.failed_attempts[1].error


def test_strategy_comparison_shows_repair_is_most_robust():
    outcomes = compare(TicketTriage)
    score = {s: sum(o.ok for o in outcomes if o.strategy == s) for s in ("naive", "tolerant")}
    repaired = [o for o in outcomes if o.strategy == "repair"]
    assert all(o.ok for o in repaired)
    assert score["naive"] < score["tolerant"] < len(MESSY_OUTPUTS)


def test_tolerant_handles_fenced_output():
    assert tolerant(dict(MESSY_OUTPUTS)["markdown fence"], TicketTriage).category == "billing"
