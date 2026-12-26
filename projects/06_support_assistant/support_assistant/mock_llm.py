"""Offline brain for the support assistant: JSON routing plus extractive grounded answers."""

from __future__ import annotations

import json
from typing import Any

from genai_kit import Message
from genai_kit.grounding import extractive_answer_handler
from genai_kit.providers.mock import last_user_text, system_text
from support_assistant.router import KeywordRouter


def support_brain(messages: list[Message], tools: Any = None) -> str:
    if system_text(messages).startswith("Classify"):
        decision = KeywordRouter().route(last_user_text(messages))
        return json.dumps(decision.model_dump(mode="json"))
    return extractive_answer_handler(messages, tools)
