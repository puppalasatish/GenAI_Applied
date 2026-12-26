"""Systems under test: two versions of the same help-desk QA bot."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from genai_kit import LLMClient, ScriptedProvider
from genai_kit.grounding import (
    IDK,
    Passage,
    build_grounded_messages,
    extractive_answer_handler,
    format_sources,
)
from genai_kit.retrieval import KnowledgeBase


@dataclass
class Output:
    answer: str
    context: str
    n_sources: int = 0


System = Callable[[str], Output]


def build_qa_system(
    kb: KnowledgeBase, client: LLMClient, k: int = 3, max_sentences: int | None = None
):
    """Retrieve k sections and answer with citations.

    `max_sentences` simulates a "be brief" prompt change by keeping only the first sentences.
    """

    def run(question: str) -> Output:
        hits = kb.search(question, k=k, min_score=0.05)
        passages = [Passage(h.record.text, h.record.metadata["title"]) for h in hits]
        if not passages:
            return Output(IDK, "")
        text = client.chat(build_grounded_messages(question, passages), label="sut").text
        if max_sentences:
            text = " ".join(re.split(r"(?<=\])\s+", text.strip())[:max_sentences])
        return Output(text, format_sources(passages), len(passages))

    return run


def offline_systems(kb: KnowledgeBase) -> dict[str, System]:
    client = LLMClient(ScriptedProvider(handler=extractive_answer_handler))
    return {
        "v1": build_qa_system(kb, client, k=3),
        # v2 "improves latency": one retrieved section and one-sentence answers.
        "v2": build_qa_system(kb, client, k=1, max_sentences=1),
    }
