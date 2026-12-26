from __future__ import annotations

from pathlib import Path

import pytest
from rag.bm25 import BM25, reciprocal_rank_fusion
from rag.chunking import by_heading, chunk_corpus, fixed_size, sentence_pack
from rag.evaluate import compare_configs, load_golden, retrieval_scores
from rag.pipeline import RagIndex, RagPipeline, load_corpus, rewrite_query

from genai_kit import LLMClient, ScriptedProvider
from genai_kit.grounding import IDK, extractive_answer_handler
from genai_kit.paths import HELPDESK_KB, HELPDESK_QA

PARAPHRASED = Path(__file__).parents[1] / "data" / "paraphrased_qa.jsonl"
TEXT = "# Doc\n\n## Alpha\n\nFirst sentence here. Second one follows.\n\n## Beta\n\nThird sentence."


@pytest.fixture(scope="module")
def corpus() -> dict[str, str]:
    return load_corpus(HELPDESK_KB)


def test_fixed_size_overlaps_and_respects_words():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = fixed_size("d", text, size=100, overlap=30)
    assert len(chunks) > 3
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert set(a.text.split()) & set(b.text.split()), "neighbours should overlap"
    assert all(w.startswith("word") for c in chunks for w in c.text.split())
    with pytest.raises(ValueError):
        fixed_size("d", text, size=50, overlap=50)


def test_sentence_pack_never_splits_sentences():
    chunks = sentence_pack("d", TEXT, max_chars=30)
    assert [c.text for c in chunks] == [
        "First sentence here.",
        "Second one follows.",
        "Third sentence.",
    ]


def test_heading_chunks_carry_titles():
    chunks = by_heading("d", TEXT)
    assert [c.title for c in chunks] == ["Doc > Alpha", "Doc > Beta"]
    assert chunks[0].id == "d:h0"


def test_bm25_prefers_rare_matching_terms():
    bm = BM25(["the cat sat", "the dog sat", "refund within fourteen days"])
    assert bm.top("refund policy", 1)[0][0] == 2
    assert bm.top("zebra", 3) == []
    assert bm.coverage("refund zebra", 2) > 0
    assert bm.coverage("zebra", 2) == 0


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert {fused[0][0], fused[1][0]} == {"a", "b"}
    assert fused[-1][0] in {"c", "d"}


def test_rewrite_query_adds_canonical_terms():
    assert rewrite_query("refund on a yearly plan").endswith("annual")
    assert rewrite_query("nothing to add") == "nothing to add"


@pytest.mark.parametrize("retriever", ["dense", "bm25", "hybrid"])
def test_every_retriever_finds_golden_docs(corpus, retriever):
    index = RagIndex(chunk_corpus(corpus, "heading"), retriever=retriever)
    scores = retrieval_scores(index, load_golden(HELPDESK_QA), k=3)
    assert scores.hit_at_k >= 0.9


def test_query_rewrite_improves_paraphrased_retrieval(corpus):
    index = RagIndex(chunk_corpus(corpus, "heading"), "hybrid")
    cases = load_golden(PARAPHRASED)
    plain = retrieval_scores(index, cases, k=3)
    rewritten = retrieval_scores(index, cases, k=3, rewrite=True)
    assert rewritten.mrr > plain.mrr
    assert rewritten.evidence_at_1 > plain.evidence_at_1


def test_compare_configs_covers_the_grid(corpus):
    rows = compare_configs(corpus, load_golden(HELPDESK_QA)[:3])
    assert len(rows) == 3 * 3 + 3
    assert all(0 <= r.mrr <= 1 for r in rows)


def test_pipeline_answers_with_valid_citations(corpus):
    client = LLMClient(ScriptedProvider(handler=extractive_answer_handler))
    pipeline = RagPipeline(RagIndex(chunk_corpus(corpus, "heading")), client)
    ans = pipeline.answer("Can I get a refund on an annual subscription?")
    assert "14 days" in ans.text and ans.grounded
    assert ans.cited_sources()[0].doc_id == "billing"
    assert client.tracer.find("rag.retrieve")


def test_pipeline_abstains_off_topic_and_flags_bad_citations(corpus):
    index = RagIndex(chunk_corpus(corpus, "heading"))
    idk = RagPipeline(index, LLMClient(ScriptedProvider(handler=extractive_answer_handler)))
    assert idk.answer("Who won the football world cup in 1998?").abstained

    liar = RagPipeline(index, LLMClient(ScriptedProvider(default="Refunds take 14 days [7].")))
    ans = liar.answer("Can I get a refund on an annual subscription?")
    assert ans.invalid_citations == [7]
    assert not ans.grounded
    assert ans.text != IDK
