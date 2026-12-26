"""Offline brain: look the order up, request the refund, then report what happened."""

from __future__ import annotations

import json
import re
from typing import Any

from genai_kit import Completion, Message, ToolCall
from genai_kit.providers.mock import last_user_text


def billing_brain(messages: list[Message], tools: Any = None) -> str | Completion:
    request = last_user_text(messages)
    order = re.search(r"ORD-\d{5}", request)
    amount = re.search(r"(\d+(?:\.\d+)?)\s*(?:usd|\$)", request, re.I)
    tool_msgs = [m for m in messages if m.role == "tool"]
    if not order:
        return "Which order should I refund? Please give the order number."
    if not tool_msgs:
        return Completion(tool_calls=[ToolCall("c1", "lookup_order", {"order_id": order[0]})])
    last = tool_msgs[-1]
    if last.name == "lookup_order":
        if last.content.startswith("ERROR"):
            return f"I couldn't find {order[0]}."
        paid = json.loads(last.content)["paid_usd"]
        value = float(amount[1]) if amount else paid
        args = {"order_id": order[0], "amount_usd": value, "reason": "customer request"}
        return Completion(tool_calls=[ToolCall("c2", "issue_refund", args)])
    if "rejected" in last.content:
        reason = last.content.split("Reason:", 1)[-1].strip()
        return f"The refund for {order[0]} was not approved by the reviewer ({reason})."
    if last.content.startswith("ERROR"):
        return f"The refund failed: {last.content.removeprefix('ERROR: ')}"
    data = json.loads(last.content)
    return f"Refund {data['refund_id']} of {data['amount_usd']:g} USD issued for {order[0]}."
