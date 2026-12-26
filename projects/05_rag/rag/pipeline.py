"""Index, retrieve and answer with citations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from genai_kit import LLMClient
from genai_kit.grounding import IDK, Passage, build_grounded_messages, check_citations
from genai_kit.retrieval import HashingEmbedder, Record, TfidfEmbedder, VectorStore
from rag.bm25 import BM25, reciprocal_rank_fusion
from rag.chunking import Chunk

Retriever = Literal["dense", "bm25", "hybrid"]

# Users say "yearly", documents say "annual". A tiny, explicit synonym map is a cheap form of
# query rewriting; with a real model the same hook can call an LLM to rephrase the question.
DEFAULT_SYNONYMS: dict[str, str] = {
    "yearly": "annual",
    "annually": "annual",
    "refunded": "refund",
    "money back": "refund",
    "2fa": "two-factor authentication",
    "passphrase": "passphrase encryption",
    "delete": "delete remove",
}


def rewrite_query(query: str, synonyms: dict[str, str] | None = None) -> str:
    """Append canonical terms for known synonyms (keeps the original wording too)."""
    lowered = query.lower()
    extra = [canon for term, canon in (synonyms or DEFAULT_SYNONYMS).items() if term in lowered]
    return f"{query} {' '.join(extra)}" if extra else query


def load_corpus(folder: str | Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.md"))}


@dataclass
class Retrieved:
    chunk: Chunk
    score: float


class RagIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        retriever: Retriever = "hybrid",
        embedder: Literal["hashing", "tfidf"] = "hashing",
        rerank: bool = True,
    ) -> None:
        self.chunks = {c.id: c for c in chunks}
        self.order = [c.id for c in chunks]
        self.retriever = retriever
        self.rerank = rerank
        texts = [f"{c.title}\n{c.text}" for c in chunks]
        self.embedder = HashingEmbedder() if embedder == "hashing" else TfidfEmbedder().fit(texts)
        self.store = VectorStore()
        for chunk, vector in zip(chunks, self.embedder.embed(texts), strict=True):
            self.store.add(Record(chunk.id, chunk.text, vector, {"doc_id": chunk.doc_id}))
        self.bm25 = BM25(texts)

    def _dense(self, query: str, k: int) -> list[tuple[str, float]]:
        hits = self.store.search(self.embedder.embed([query])[0], k)
        return [(h.record.id, h.score) for h in hits]

    def _sparse(self, query: str, k: int) -> list[tuple[str, float]]:
        return [(self.order[i], s) for i, s in self.bm25.top(query, k)]

    def retrieve(self, query: str, k: int = 3) -> list[Retrieved]:
        if self.retriever == "dense":
            ranked = self._dense(query, k)
        elif self.retriever == "bm25":
            ranked = self._sparse(query, k)
        else:
            pool = max(10, k * 3)
            dense = [cid for cid, _ in self._dense(query, pool)]
            sparse = [cid for cid, _ in self._sparse(query, pool)]
            fused = reciprocal_rank_fusion([dense, sparse])[:pool]
            ranked = self._rerank(query, fused)[:k] if self.rerank else fused[:k]
        return [Retrieved(self.chunks[cid], score) for cid, score in ranked]

    def _rerank(self, query: str, fused: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Second stage: reorder the fused pool by IDF-weighted query-term coverage.

        A stand-in for a cross-encoder reranker: cheap retrievers cast a wide net, then a
        more careful scorer orders the short list. The fused score breaks ties.
        """
        position = {cid: i for i, cid in enumerate(self.order)}
        scored = [(cid, self.bm25.coverage(query, position[cid]), rrf) for cid, rrf in fused]
        scored.sort(key=lambda x: (-x[1], -x[2], x[0]))
        return [(cid, cov) for cid, cov, _ in scored]


@dataclass
class RagAnswer:
    question: str
    text: str
    sources: list[Retrieved]
    cited: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)

    @property
    def abstained(self) -> bool:
        return self.text.strip() == IDK

    @property
    def grounded(self) -> bool:
        """Answered, cited at least one source, and every citation points at a real source."""
        return not self.abstained and bool(self.cited) and not self.invalid_citations

    def cited_sources(self) -> list[Chunk]:
        return [self.sources[i - 1].chunk for i in self.cited]


class RagPipeline:
    def __init__(
        self,
        index: RagIndex,
        client: LLMClient,
        k: int = 3,
        min_score: float = 0.0,
        rewrite: bool = True,
    ):
        self.index = index
        self.client = client
        self.k = k
        self.min_score = min_score
        self.rewrite = rewrite

    def answer(self, question: str) -> RagAnswer:
        with self.client.tracer.span("rag.answer", question=question) as span:
            query = rewrite_query(question) if self.rewrite else question
            with self.client.tracer.span("rag.retrieve", query=query):
                hits = [h for h in self.index.retrieve(query, self.k) if h.score > self.min_score]
            if not hits:
                return RagAnswer(question, IDK, [])
            passages = [Passage(h.chunk.text, h.chunk.title, h.chunk.id) for h in hits]
            text = self.client.chat(
                build_grounded_messages(question, passages), label="rag.generate"
            ).text
            valid, invalid = check_citations(text, len(hits))
            span.set(sources=[h.chunk.id for h in hits], cited=valid, invalid=invalid)
            return RagAnswer(question, text, hits, valid, invalid)
