"""Demo: ask the help-desk knowledge base and evaluate retrieval configurations.

Run:  python projects/05_rag/demo.py ["your question"]
"""

from __future__ import annotations

import sys
from pathlib import Path

from rag.chunking import chunk_corpus
from rag.evaluate import answer_scores, compare_configs, load_golden, render_scores
from rag.pipeline import RagIndex, RagPipeline, load_corpus, rewrite_query

from genai_kit import LLMClient, ScriptedProvider, get_provider
from genai_kit.grounding import extractive_answer_handler
from genai_kit.paths import HELPDESK_KB, HELPDESK_QA

PARAPHRASED = Path(__file__).parent / "data" / "paraphrased_qa.jsonl"

QUESTIONS = [
    "How long do I have to get a refund on a yearly plan?",
    "What happens if I edit the same note on my phone and laptop?",
    "Can support recover my vault passphrase?",
    "Who won the football world cup in 1998?",
]


def main(argv: list[str]) -> None:
    corpus = load_corpus(HELPDESK_KB)
    golden = load_golden(HELPDESK_QA)
    client = LLMClient(get_provider(ScriptedProvider(handler=extractive_answer_handler)))
    pipeline = RagPipeline(RagIndex(chunk_corpus(corpus, "heading"), "hybrid"), client, k=3)

    if not argv:
        q = "How long do I have to get my money back on a yearly plan?"
        print(f"Top chunks for: {q!r}")
        for label, query in (("as asked", q), ("rewritten", rewrite_query(q))):
            top = [r.chunk.id for r in pipeline.index.retrieve(query, 3)]
            print(f"  {label:<10} -> {top}")
    for question in argv or QUESTIONS:
        ans = pipeline.answer(question)
        print(f"\nQ: {question}\nA: {ans.text}")
        for n in ans.cited:
            print(f"   [{n}] {ans.sources[n - 1].chunk.title}")

    paraphrased = load_golden(PARAPHRASED)
    for name, cases in (("golden", golden), ("paraphrased", paraphrased)):
        print(f"\nRetrieval quality on {len(cases)} {name} questions:\n")
        print(render_scores(compare_configs(corpus, cases)))
    scores = answer_scores(pipeline, golden)
    print(
        f"\nAnswers (heading/hybrid): must-include {scores.must_include:.0%}, "
        f"grounded {scores.grounded:.0%}, abstained {scores.abstained:.0%}"
    )
    print(f"\n{client.cost.summary()}")


if __name__ == "__main__":
    main(sys.argv[1:])
