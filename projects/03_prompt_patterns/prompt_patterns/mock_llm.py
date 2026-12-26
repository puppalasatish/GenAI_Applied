"""Scripted brain for the intent classifier.

With examples in the prompt it behaves like a nearest-neighbour reader of those
examples; without examples it can only match label names, which is roughly how a
model with no demonstrations leans on the label vocabulary. Numbers produced
with it illustrate the mechanics, not the quality of any real model.
"""

from __future__ import annotations

import re
from typing import Any

from genai_kit.providers.mock import last_user_text, system_text
from genai_kit.retrieval import tokenize
from genai_kit.types import Message

_EXAMPLE = re.compile(r"Input: (.*?)\nIntent: (\w+)")
_QUERY = re.compile(r"<user_data>\n(.*?)\n</user_data>", re.DOTALL)


def nearest_example_handler(messages: list[Message], tools: Any = None) -> str:
    prompt = last_user_text(messages)
    match = _QUERY.search(prompt)
    query = set(tokenize(match.group(1) if match else prompt))
    best_label, best_score = None, 0.0
    for text, label in _EXAMPLE.findall(prompt):
        terms = set(tokenize(text))
        score = len(query & terms) / (len(query | terms) or 1)
        if score > best_score:
            best_label, best_score = label, score
    if best_label:
        return best_label
    labels = re.findall(r"from: ([\w, ]+)\.", system_text(messages))
    for label in labels[0].split(", ") if labels else []:
        if set(tokenize(label.replace("_", " "))) & query:
            return label
    return "unknown"
