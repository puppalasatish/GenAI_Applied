"""Scripted brain for offline runs: a rule-based ticket triager that answers in JSON."""

from __future__ import annotations

import json
import re
from typing import Any

from genai_kit.types import Message

_CATEGORY_KEYWORDS = {
    "billing": ("charge", "charged", "invoice", "refund", "payment", "billed", "card"),
    "account": ("password", "login", "log in", "sign in", "username", "2fa", "locked"),
    "feedback": ("love", "suggest", "feature", "wish", "would be great"),
    "technical": ("error", "crash", "sync", "bug", "slow", "not working", "export", "freez"),
}
_AREAS = {
    "sync": "sync",
    "export": "export",
    "invoice": "billing",
    "charge": "billing",
    "refund": "billing",
    "password": "login",
    "sign in": "login",
}
_NEGATIVE = ("angry", "frustrat", "terrible", "annoy", "unacceptable", "twice", "again", "lost")
_POSITIVE = ("love", "great", "thanks", "thank you", "awesome", "nice")


def triage(ticket: str) -> dict[str, Any]:
    text = ticket.lower()
    category = next(
        (cat for cat, words in _CATEGORY_KEYWORDS.items() if any(w in text for w in words)),
        "other",
    )
    if any(w in text for w in ("urgent", "asap", "immediately", "outage", "all users")):
        priority = "urgent"
    elif any(w in text for w in ("cannot", "can't", "blocked", "twice", "double", "lost")):
        priority = "high"
    elif category == "feedback":
        priority = "low"
    else:
        priority = "medium"
    score = sum(w in text for w in _POSITIVE) - sum(w in text for w in _NEGATIVE)
    sentiment = max(-1.0, min(1.0, score / 3))
    first_sentence = re.split(r"(?<=[.!?])\s+", ticket.strip())[0]
    summary = first_sentence[:157] + "..." if len(first_sentence) > 160 else first_sentence
    actions = {
        "billing": ["Check payment history", "Confirm refund eligibility"],
        "account": ["Verify identity", "Send password reset link"],
        "technical": ["Collect app version and device", "Reproduce the issue"],
        "feedback": ["Log feature request"],
        "other": ["Ask a clarifying question"],
    }[category]
    area = next((a for k, a in _AREAS.items() if k in text), None)
    return {
        "category": category,
        "priority": priority,
        "summary": summary,
        "product_area": area,
        "sentiment": round(sentiment, 2),
        "action_items": actions,
    }


def triage_handler(messages: list[Message], tools: Any = None) -> str:
    ticket = next(m.content for m in messages if m.role == "user")
    return json.dumps(triage(ticket))
