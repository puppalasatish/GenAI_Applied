"""Few-shot example selection by similarity, with label diversity and a token budget."""

from __future__ import annotations

from dataclasses import dataclass

from genai_kit.accounting import estimate_tokens
from genai_kit.retrieval import HashingEmbedder, cosine


@dataclass(frozen=True)
class Example:
    input: str
    label: str

    def render(self) -> str:
        return f"Input: {self.input}\nIntent: {self.label}"


class FewShotSelector:
    def __init__(self, examples: list[Example], embedder: HashingEmbedder | None = None):
        self.examples = examples
        self.embedder = embedder or HashingEmbedder()
        self.vectors = self.embedder.embed([e.input for e in examples])

    def select(self, query: str, k: int = 4, token_budget: int | None = None) -> list[Example]:
        """Most similar examples first, but at most one per label until every label
        that appears in the top candidates is represented (a light form of MMR)."""
        if k <= 0:
            return []
        q = self.embedder.embed([query])[0]
        ranked = sorted(
            range(len(self.examples)),
            key=lambda i: (-cosine(q, self.vectors[i]), i),
        )
        chosen: list[Example] = []
        seen_labels: set[str] = set()
        for diverse_pass in (True, False):
            for i in ranked:
                ex = self.examples[i]
                if ex in chosen or (diverse_pass and ex.label in seen_labels):
                    continue
                chosen.append(ex)
                seen_labels.add(ex.label)
                if len(chosen) == k:
                    break
            if len(chosen) == k:
                break
        if token_budget is not None:
            used, kept = 0, []
            for ex in chosen:
                cost = estimate_tokens(ex.render())
                if used + cost > token_budget:
                    break
                kept.append(ex)
                used += cost
            chosen = kept
        return chosen


def format_examples(examples: list[Example]) -> str:
    return "\n\n".join(ex.render() for ex in examples)
