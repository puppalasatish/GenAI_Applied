"""Intent routing: a cheap keyword router and an LLM router with a safe fallback."""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, Field

from genai_kit import LLMClient, Message
from genai_kit.structured import StructuredOutputError, generate_structured

ORDER_ID = re.compile(r"\bORD-?(\d{5})\b", re.IGNORECASE)


class Route(StrEnum):
    FAQ = "faq"
    ORDER_STATUS = "order_status"
    REFUND = "refund"
    HUMAN = "human"
    SMALLTALK = "smalltalk"


class RouteDecision(BaseModel):
    route: Route
    order_id: str | None = Field(default=None, description="ORD-##### if mentioned")
    confidence: float = Field(ge=0, le=1)


def find_order_id(text: str) -> str | None:
    match = ORDER_ID.search(text)
    return f"ORD-{match.group(1)}" if match else None


_RULES: list[tuple[Route, re.Pattern[str]]] = [
    (Route.HUMAN, re.compile(r"\b(human|person|agent|someone real|complain)\b", re.I)),
    (Route.REFUND, re.compile(r"\b(refund|money back|reimburse)\b", re.I)),
    (Route.ORDER_STATUS, re.compile(r"\b(where is|track|status of|my order|shipped)\b", re.I)),
    (Route.SMALLTALK, re.compile(r"^\s*(hi|hello|hey|thanks|thank you|bye)\b", re.I)),
]


class KeywordRouter:
    """Transparent rules. Fast, free and predictable; misses anything phrased differently."""

    def route(self, text: str) -> RouteDecision:
        order_id = find_order_id(text)
        for route, pattern in _RULES:
            if pattern.search(text):
                return RouteDecision(route=route, order_id=order_id, confidence=0.9)
        return RouteDecision(route=Route.FAQ, order_id=order_id, confidence=0.5)


ROUTER_SYSTEM = (
    "Classify the customer's message for a help desk. Routes: "
    "faq (product questions), order_status (where is / track an order), "
    "refund (wants money back), human (asks for a person or is upset), "
    "smalltalk (greetings, thanks). Extract the order id if present."
)


class LLMRouter:
    """Asks the model for a validated RouteDecision; falls back to keywords on failure."""

    def __init__(self, client: LLMClient, fallback: KeywordRouter | None = None) -> None:
        self.client = client
        self.fallback = fallback or KeywordRouter()
        self.fallbacks_used = 0

    def route(self, text: str) -> RouteDecision:
        messages = [Message.system(ROUTER_SYSTEM), Message.user(text)]
        try:
            result = generate_structured(
                self.client, RouteDecision, messages, max_attempts=2, label="route"
            )
        except StructuredOutputError:
            self.fallbacks_used += 1
            return self.fallback.route(text)
        decision = result.value
        # Never trust a model-extracted id that is not literally in the message.
        if decision.order_id and decision.order_id.upper() not in text.upper():
            decision.order_id = find_order_id(text)
        return decision
