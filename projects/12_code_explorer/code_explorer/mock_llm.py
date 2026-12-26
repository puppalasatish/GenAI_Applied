"""Offline stand-in for the model in the explorer's tool loop.

It does what a small model would: spot identifiers in the question, call a lookup tool,
then summarise the tool result. Good enough to exercise the loop end to end.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from genai_kit import Completion, Message, ToolCall
from genai_kit.providers.mock import last_user_text

_IDENT = re.compile(r"(`?)([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_]\w*)*)`?")


def _looks_like_code(tick: str, word: str) -> bool:
    """Plain English words ("handle") are not identifiers unless written in backticks."""
    return bool(tick) or "_" in word or "." in word or any(ch.isupper() for ch in word[1:])


def explorer_brain(known_names: set[str]) -> Callable[[list[Message], Any], Completion | str]:
    def brain(messages: list[Message], tools: Any = None) -> Completion | str:
        last = messages[-1]
        if last.role == "tool":
            first = last.content.splitlines()[0] if last.content else ""
            if first.startswith("No "):
                return f"I looked it up but found nothing: {first}"
            return f"From the index ({last.name}):\n{last.content}"
        question = last_user_text(messages)
        candidates = [
            word
            for tick, word in _IDENT.findall(question)
            if _looks_like_code(tick, word) and word.split(".")[-1] in known_names
        ]
        if not candidates:  # no identifier: fall back to a keyword search
            query = " ".join(re.findall(r"[A-Za-z]{4,}", question))
            return Completion(tool_calls=[ToolCall("call_1", "search_code", {"query": query})])
        name = max(candidates, key=len)
        wants_usage = re.search(r"\b(use[sd]?|using|call(?:s|ed)?|depend)", question, re.I)
        tool = "find_usages" if wants_usage else "find_definition"
        return Completion(tool_calls=[ToolCall("call_1", tool, {"name": name})])

    return brain
