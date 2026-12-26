"""LLM-as-judge with a fixed rubric and validated output."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from evals.metrics import contains_all, numbers_supported, token_f1
from genai_kit import LLMClient, Message
from genai_kit.providers.mock import last_user_text
from genai_kit.structured import StructuredOutputError, generate_structured

JUDGE_SYSTEM = """You are grading a help-desk answer.
Score 1-5 for correctness and completeness against the reference answer:
5 = fully correct and complete, 4 = correct with minor omissions, 3 = partly correct,
2 = mostly wrong or missing the key fact, 1 = wrong or refuses when the answer exists.
Set faithful=false if the answer states anything not supported by the context.
Give a one-sentence reason. Judge only the content, not the style or length."""


class Verdict(BaseModel):
    score: int = Field(ge=1, le=5)
    faithful: bool
    reason: str = Field(min_length=3)


class LLMJudge:
    def __init__(self, client: LLMClient) -> None:
        self.client = client
        self.failures = 0

    def judge(self, question: str, reference: str, answer: str, context: str) -> Verdict | None:
        prompt = (
            f"Question: {question}\nReference answer: {reference}\n"
            f"Context:\n{context}\n\nAnswer to grade: {answer}"
        )
        messages = [Message.system(JUDGE_SYSTEM), Message.user(prompt)]
        try:
            return generate_structured(self.client, Verdict, messages, label="judge").value
        except StructuredOutputError:
            self.failures += 1  # a broken judge must be visible, not silently scored as 0
            return None


def _field(prompt: str, name: str, until: str) -> str:
    match = re.search(rf"{name}:\s*(.*?)\n(?:{until})", prompt, re.S)
    return match.group(1).strip() if match else ""


def heuristic_judge_brain(messages: list[Message], tools: Any = None) -> str:
    """Offline stand-in for a judge model: overlap with the reference plus a number check."""
    prompt = last_user_text(messages)
    reference = _field(prompt, "Reference answer", "Context:")
    context = _field(prompt, "Context", "\nAnswer to grade:")
    answer = prompt.rsplit("Answer to grade:", 1)[-1].strip()
    # Key facts: numbers if there are any, otherwise capitalised words after the first word.
    key_terms = re.findall(r"\d+(?:\.\d+)?", reference) or re.findall(
        r"(?<!^)\b[A-Z][a-zA-Z-]+\b", reference
    )
    quality = 0.6 * contains_all(answer, key_terms) + 0.4 * token_f1(answer, reference)
    score = max(1, min(5, 1 + round(quality * 5)))
    faithful = bool(numbers_supported(answer, context))
    reason = "key facts present" if score >= 4 else "key facts missing or incomplete"
    return json.dumps({"score": score, "faithful": faithful, "reason": reason})
