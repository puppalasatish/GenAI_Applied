"""Offline brains for the planner, writer and critic roles."""

from __future__ import annotations

import json
import re
from typing import Any

from genai_kit import Message
from genai_kit.providers.mock import last_user_text, system_text

TOPICS = {
    "plus": "What does the Plus plan include and cost?",
    "team": "What does the Team plan include and cost?",
    "refund": "What are the refund rules for subscriptions?",
    "sync": "How does sync work?",
    "export": "Which export formats are available?",
    "student": "What discount do students get?",
}


def plan_brain(goal: str) -> str:
    steps = []
    for keyword, question in TOPICS.items():
        if keyword in goal.lower():
            steps.append({"worker": "research", "task": question})
    for expression in re.findall(r"\(([\d\s.+\-*/()]+)\)", goal):
        steps.append({"worker": "math", "task": expression.strip()})
    for i, step in enumerate(steps, start=1):
        step["id"] = i
    return json.dumps({"goal": goal, "steps": steps})


def _first_sentences(text: str, n: int = 2) -> str:
    return " ".join(re.split(r"(?<=[.!?])\s+", text.strip())[:n])


def write_brain(prompt: str) -> str:
    evidence = prompt.split("Evidence:", 1)[1].split("Reviewer feedback:", 1)[0]
    feedback = prompt.split("Reviewer feedback:", 1)[1] if "Reviewer feedback:" in prompt else ""
    lines, sources = ["Briefing:"], []
    for block in re.split(r"\n- ", "\n" + evidence.strip()):
        if not block.strip():
            continue
        header, _, body = block.partition("\n")
        body = body.strip()
        source = re.search(r"\(source: ([^)]+)\)$", body)
        if source:
            sources.append(source.group(1))
            body = body[: source.start()].strip()
        if header.startswith("math"):
            lines.append(f"- Calculation: {body}.")
        else:
            lines.append(f"- {_first_sentences(body)}")
    if "source" in feedback.lower() and sources:
        lines.append("Sources: " + "; ".join(dict.fromkeys(sources)))
    return "\n".join(lines)


def critic_brain(prompt: str) -> str:
    draft = prompt.split("Draft:", 1)[1]
    issues = []
    if "Sources:" not in draft:
        issues.append("add a 'Sources:' line naming the help articles used")
    return json.dumps({"approved": not issues, "issues": issues})


def multi_agent_brain(messages: list[Message], tools: Any = None) -> str:
    system, prompt = system_text(messages), last_user_text(messages)
    if "You are the planner" in system:
        return plan_brain(prompt.removeprefix("Goal: "))
    if "You are the critic" in system:
        return critic_brain(prompt)
    return write_brain(prompt)
