"""Offline brain for the MCP demo: decides to call an MCP tool, then summarises the result."""

from __future__ import annotations

import json
from typing import Any

from genai_kit import Completion, Message, ToolCall
from genai_kit.providers.mock import last_user_text


def notes_agent_brain(messages: list[Message], tools: list[dict] | None = None) -> Any:
    tool_msgs = [m for m in messages if m.role == "tool"]
    available = {t["name"] for t in tools or []}
    if not tool_msgs and "search_notes" in available:
        query = last_user_text(messages).rstrip("?")
        return Completion(tool_calls=[ToolCall("call_1", "search_notes", {"query": query})])
    if not tool_msgs:
        return "I have no way to look that up."
    try:
        found = json.loads(tool_msgs[-1].content)
    except json.JSONDecodeError:
        return f"The notes server reported a problem: {tool_msgs[-1].content}"
    if not found:
        return "I couldn't find a matching note."
    titles = ", ".join(f'"{n["title"]}"' for n in found)
    return f"I found {len(found)} matching note(s): {titles}. First one says: {found[0]['body']}"
