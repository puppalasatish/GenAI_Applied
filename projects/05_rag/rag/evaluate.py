"""Retrieval and answer evaluation against the golden QA set."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from rag.chunking import CHUNKERS, chunk_corpus
from rag.pipeline import RagIndex, RagPipeline, rewrite_query


def load_golden(path: str | Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@dataclass
class RetrievalScores:
    config: str
    chunks: int
    hit_at_1: float
    hit_at_k: float
    mrr: float
    evidence_at_1: float
    evidence_at_k: float


def _has_evidence(text: str, phrases: list[str]) -> bool:
    return all(p.lower() in text.lower() for p in phrases)


def retrieval_scores(
    index: RagIndex,
    golden: list[dict],
    k: int = 3,
    config: str = "",
    rewrite: bool = False,
) -> RetrievalScores:
    """Doc-level hit@1, hit@k and MRR, plus evidence@1/@k: a retrieved chunk contains every
    must_include phrase, i.e. the answer is really inside the context the model will see."""
    hits1 = hitsk = ev1 = evk = 0
    rr = 0.0
    for case in golden:
        query = rewrite_query(case["question"]) if rewrite else case["question"]
        retrieved = index.retrieve(query, k)
        ranked = [r.chunk.doc_id for r in retrieved]
        evidence = [_has_evidence(r.chunk.text, case["must_include"]) for r in retrieved]
        ev1 += bool(evidence[:1] and evidence[0])
        evk += any(evidence)
        hits1 += ranked[:1] == [case["doc_id"]]
        if case["doc_id"] in ranked:
            hitsk += 1
            rr += 1 / (ranked.index(case["doc_id"]) + 1)
    n = len(golden)
    return RetrievalScores(
        config, len(index.chunks), hits1 / n, hitsk / n, rr / n, ev1 / n, evk / n
    )


def compare_configs(
    corpus: dict[str, str], golden: list[dict], k: int = 3
) -> list[RetrievalScores]:
    """Every chunker x retriever, then the best stack with reranking and query rewriting."""
    rows = []
    for strategy in CHUNKERS:
        chunks = chunk_corpus(corpus, strategy)
        for retriever in ("dense", "bm25", "hybrid"):
            index = RagIndex(chunks, retriever=retriever, rerank=False)
            rows.append(retrieval_scores(index, golden, k, f"{strategy}/{retriever}"))
    heading = chunk_corpus(corpus, "heading")
    tfidf = RagIndex(heading, retriever="dense", embedder="tfidf")
    rows.append(retrieval_scores(tfidf, golden, k, "heading/tfidf"))
    reranked = RagIndex(heading, retriever="hybrid", rerank=True)
    rows.append(retrieval_scores(reranked, golden, k, "heading/hyb+rerank"))
    rows.append(retrieval_scores(reranked, golden, k, "  + query rewrite", rewrite=True))
    return rows


def render_scores(rows: list[RetrievalScores], k: int = 3) -> str:
    header = f"{'config':<20}{'chunks':>7}{'hit@1':>7}{f'hit@{k}':>7}{'MRR':>6}"
    lines = [header + f"{'evid@1':>8}{f'evid@{k}':>8}"]
    for r in rows:
        lines.append(
            f"{r.config:<20}{r.chunks:>7}{r.hit_at_1:>7.2f}{r.hit_at_k:>7.2f}{r.mrr:>6.2f}"
            f"{r.evidence_at_1:>8.2f}{r.evidence_at_k:>8.2f}"
        )
    return "\n".join(lines)


@dataclass
class AnswerScores:
    must_include: float
    grounded: float
    abstained: float


def answer_scores(pipeline: RagPipeline, golden: list[dict]) -> AnswerScores:
    inc = grounded = abstained = 0
    for case in golden:
        ans = pipeline.answer(case["question"])
        inc += all(p.lower() in ans.text.lower() for p in case["must_include"])
        grounded += ans.grounded
        abstained += ans.abstained
    n = len(golden)
    return AnswerScores(inc / n, grounded / n, abstained / n)
