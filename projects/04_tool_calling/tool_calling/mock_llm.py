"""Scripted brain that plans tool calls from the request and summarises tool results."""

from __future__ import annotations

import json
import re
from typing import Any

from genai_kit.types import Completion, Message, ToolCall

_WEATHER = re.compile(r"weather in ([A-Z][a-zA-Z]+(?: [A-Z][a-z]+)?)")
_CONVERT = re.compile(r"convert ([\d.]+) ([A-Za-z]{3}) (?:to|into) ([A-Za-z]{3})", re.IGNORECASE)
_MATH = re.compile(r"(?:what is|calculate|compute)\s+([\d\s.+\-*/()^%]*\d\)?)", re.IGNORECASE)


def plan_calls(text: str, available: set[str], prefix: str) -> list[ToolCall]:
    calls: list[tuple[str, dict[str, Any]]] = []
    for match in _WEATHER.finditer(text):
        unit = "fahrenheit" if "fahrenheit" in text.lower() else "celsius"
        calls.append(("get_weather", {"city": match.group(1), "unit": unit}))
    for match in _CONVERT.finditer(text):
        amount, src, dst = match.groups()
        calls.append(
            (
                "convert_currency",
                {"amount": float(amount), "from_currency": src, "to_currency": dst},
            )
        )
    for match in _MATH.finditer(text):
        calls.append(("calculate", {"expression": match.group(1).strip()}))
    return [
        ToolCall(f"{prefix}_{i}", name, args)
        for i, (name, args) in enumerate(calls)
        if name in available
    ]


def _describe(name: str, content: str) -> str:
    if content.startswith("ERROR"):
        return f"I could not complete {name}: {content.removeprefix('ERROR: ')}"
    data = json.loads(content)
    if name == "get_weather":
        unit = "C" if data["unit"] == "celsius" else "F"
        return f"{data['city']} is {data['temperature']} {unit} with {data['conditions']}."
    if name == "convert_currency":
        return f"{data['amount']:g} {data['from']} is about {data['converted']:.2f} {data['to']}."
    if name == "calculate":
        return f"{data['expression']} = {data['value']:g}."
    return content


def tool_brain(messages: list[Message], tools: list[dict[str, Any]] | None = None) -> Completion:
    last_user = max(i for i, m in enumerate(messages) if m.role == "user")
    request = messages[last_user].content
    after = messages[last_user + 1 :]
    available = {t["name"] for t in tools or []}
    tool_msgs = [m for m in after if m.role == "tool"]

    if not tool_msgs:
        calls = plan_calls(request, available, prefix=f"call{len(messages)}")
        if calls:
            return Completion(tool_calls=calls)
        return Completion("I can check the weather, convert currencies and do arithmetic.")

    rounds = sum(1 for m in after if m.role == "assistant" and m.tool_calls)
    bad_args = [m for m in tool_msgs if "invalid arguments" in m.content]
    if bad_args and rounds < 2:
        # Self-correction: re-plan the calls with the right argument names.
        return Completion(tool_calls=plan_calls(request, available, prefix=f"retry{len(messages)}"))

    latest: dict[str, str] = {}
    for m in tool_msgs:  # later results for the same tool replace earlier failures
        latest[f"{m.name}:{m.tool_call_id.split('_')[-1]}"] = _describe(m.name or "", m.content)
    return Completion(" ".join(latest.values()))
