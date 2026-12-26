"""Grounded question answering helpers shared by the RAG-style projects.

Includes an *extractive* scripted brain: offline, it answers by picking the
source sentences that best overlap the question and cites them. It obeys the
same contract as a real model prompted with GROUNDED_SYSTEM, so the code
around it (citation checks, evals, streaming) is exercised realistically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from genai_kit.providers.mock import last_user_text
from genai_kit.retrieval import tokenize
from genai_kit.types import Message

IDK = "I don't know based on the available documents."

GROUNDED_SYSTEM = (
    "You answer questions using ONLY the numbered sources provided. "
    "Cite each statement with its source number in square brackets, e.g. [2]. "
    f"If the sources do not contain the answer, reply exactly: {IDK}"
)

_SOURCE_LINE = re.compile(r"^\[(\d+)\] \((.*?)\) (.*)$")
_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Passage:
    text: str
    title: str
    ref_id: str = ""


def format_sources(passages: list[Passage]) -> str:
    lines = []
    for i, p in enumerate(passages, start=1):
        flat = " ".join(p.text.split())
        lines.append(f"[{i}] ({p.title}) {flat}")
    return "\n".join(lines)


def build_grounded_messages(
    question: str,
    passages: list[Passage],
    *,
    system: str = GROUNDED_SYSTEM,
    history: list[Message] | None = None,
) -> list[Message]:
    user = f"Sources:\n{format_sources(passages)}\n\nQuestion: {question.strip()}"
    return [Message.system(system), *(history or []), Message.user(user)]


def parse_citations(text: str) -> list[int]:
    seen: list[int] = []
    for match in _CITATION.findall(text):
        n = int(match)
        if n not in seen:
            seen.append(n)
    return seen


def check_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]:
    """Split cited numbers into (valid, out_of_range)."""
    cited = parse_citations(text)
    return [c for c in cited if 1 <= c <= n_sources], [c for c in cited if not 1 <= c <= n_sources]


def _sentences(text: str) -> list[str]:
    text = re.sub(r"(^|\s)[-*]\s+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 3]


def extractive_answer_handler(messages: list[Message], tools: Any = None) -> str:
    prompt = last_user_text(messages)
    question = prompt.rsplit("Question:", 1)[-1].strip()
    q_terms = set(tokenize(question))
    candidates: list[tuple[float, int, int, str]] = []
    for line in prompt.splitlines():
        match = _SOURCE_LINE.match(line)
        if not match:
            continue
        idx, title, body = int(match.group(1)), match.group(2), match.group(3)
        title_terms = set(tokenize(title))
        for pos, sentence in enumerate(_sentences(body)):
            terms = set(tokenize(sentence))
            score = len(q_terms & terms) + 0.5 * len(q_terms & title_terms)
            if q_terms & terms:
                candidates.append((score, -idx, -pos, f"{sentence} [{idx}]"))
    if not candidates:
        return IDK
    candidates.sort(reverse=True)
    best = candidates[0]
    picked = [best[3]]
    for cand in candidates[1:]:
        if cand[0] >= 0.75 * best[0] and cand[0] >= 2 and len(picked) < 2:
            picked.append(cand[3])
    return " ".join(picked)
