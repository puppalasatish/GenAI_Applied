"""Compare three ways of turning model text into a validated object.

naive     -> model_validate_json(text): strict, fails on any wrapping or mistake
tolerant  -> extract JSON from prose/fences, then validate
repair    -> tolerant + feed validation errors back to the model and retry
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from genai_kit import LLMClient, Message, ScriptedProvider
from genai_kit.jsonutil import JSONExtractionError
from genai_kit.structured import StructuredOutputError, generate_structured, parse_model
from structured_output.mock_llm import triage_handler

_VALID = (
    '{"category": "billing", "priority": "high", "summary": "Charged twice for March", '
    '"product_area": "billing", "sentiment": -0.33, "action_items": ["Check payment history"]}'
)

# Realistic ways a model reply goes wrong, each paired with a short label.
MESSY_OUTPUTS: list[tuple[str, str]] = [
    ("clean json", _VALID),
    ("markdown fence", f"```json\n{_VALID}\n```"),
    ("prose around json", f"Here is the triage you asked for:\n{_VALID}\nLet me know!"),
    (
        "enum casing",
        _VALID.replace('"billing", "priority": "high"', '"Billing", "priority": "HIGH"'),
    ),
    ("missing field", _VALID.replace('"priority": "high", ', "")),
    ("out of range", _VALID.replace("-0.33", "-1.7")),
    ("trailing comma", _VALID.replace("]}", "],}")),
    ("extra field", _VALID.replace("}", ', "confidence": 0.9}')),
]

TICKET = "I was charged twice for March. Please refund the duplicate."


def naive(text: str, model: type[BaseModel]) -> BaseModel:
    return model.model_validate_json(text)


def tolerant(text: str, model: type[BaseModel]) -> BaseModel:
    return parse_model(model, text)


def repair(text: str, model: type[BaseModel]) -> BaseModel:
    """First reply is the messy text; later replies come from the scripted brain."""
    client = LLMClient(ScriptedProvider([text], handler=triage_handler))
    return generate_structured(client, model, [Message.user(TICKET)], max_attempts=3).value


STRATEGIES: dict[str, Callable[[str, type[BaseModel]], BaseModel]] = {
    "naive": naive,
    "tolerant": tolerant,
    "repair": repair,
}


@dataclass
class Outcome:
    case: str
    strategy: str
    ok: bool
    error: str = ""


def compare(model: type[BaseModel]) -> list[Outcome]:
    outcomes = []
    for case, text in MESSY_OUTPUTS:
        for name, strategy in STRATEGIES.items():
            try:
                strategy(text, model)
                outcomes.append(Outcome(case, name, True))
            except (ValidationError, JSONExtractionError, StructuredOutputError) as exc:
                outcomes.append(Outcome(case, name, False, type(exc).__name__))
    return outcomes


def render_table(outcomes: list[Outcome]) -> str:
    names = list(STRATEGIES)
    lines = [f"{'case':<20}" + "".join(f"{n:>10}" for n in names)]
    for case, _ in MESSY_OUTPUTS:
        row = {o.strategy: o.ok for o in outcomes if o.case == case}
        lines.append(f"{case:<20}" + "".join(f"{'ok' if row[n] else 'FAIL':>10}" for n in names))
    totals = {n: sum(o.ok for o in outcomes if o.strategy == n) for n in names}
    lines.append(
        f"{'success':<20}" + "".join(f"{totals[n]:>8}/{len(MESSY_OUTPUTS)}" for n in names)
    )
    return "\n".join(lines)
