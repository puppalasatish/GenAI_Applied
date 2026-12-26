"""Retrieval building blocks implemented from scratch (no numpy, no vector DB).

* `HashingEmbedder` - signed feature hashing of unigrams and bigrams. Stateless,
  so documents can be added at any time; similar to a bag-of-words model.
* `TfidfEmbedder`   - classic TF-IDF over a fitted vocabulary.
* `VectorStore`     - brute-force cosine search with metadata filters and JSON persistence.
* `KnowledgeBase`   - convenience wrapper: markdown folder -> sections -> searchable store.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

STOPWORDS = frozenset(
    """a an the and or but of to in on for is are was were be been being by with as at it
    its this that these those from how what when where which who why do does did can could
    i me my you your we our us they them their he she his her will would should shall may
    might there here if then than so not no yes about into over also just only any all""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+")


def normalize(word: str) -> str:
    """Very light suffix stripping so 'plans'/'plan', 'refunded'/'refund' and
    'changed'/'change' meet. Deliberately crude; good enough for a demo-sized corpus."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if len(word) > 5 and word.endswith("ed") and not word.endswith("eed"):
        word = word[:-2]
    elif len(word) > 6 and word.endswith("ing"):
        word = word[:-3]
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    words = _TOKEN.findall(text.lower())
    if drop_stopwords:
        words = [w for w in words if w not in STOPWORDS]
    return [normalize(w) for w in words]


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    return vector if norm == 0 else [v / norm for v in vector]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return 0.0 if na == 0 or nb == 0 else dot / (na * nb)


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 1024, bigram_weight: float = 0.5) -> None:
        self.dim = dim
        self.bigram_weight = bigram_weight

    def _slot(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        n = int.from_bytes(digest, "little")
        return n % self.dim, (1.0 if (n >> 63) & 1 else -1.0)

    def embed_one(self, text: str) -> list[float]:
        tokens = tokenize(text)
        counts: Counter[str] = Counter(tokens)
        counts.update(
            {f"{a}_{b}": self.bigram_weight for a, b in zip(tokens, tokens[1:], strict=False)}
        )
        vector = [0.0] * self.dim
        for feature, count in counts.items():
            slot, sign = self._slot(feature)
            weight = 1 + math.log(count) if count >= 1 else count
            vector[slot] += sign * weight
        return l2_normalize(vector)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


class TfidfEmbedder:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []

    def fit(self, corpus: Iterable[str]) -> TfidfEmbedder:
        docs = [set(tokenize(text)) for text in corpus]
        df: Counter[str] = Counter(term for doc in docs for term in doc)
        self.vocab = {term: i for i, term in enumerate(sorted(df))}
        n = len(docs)
        self.idf = [math.log((1 + n) / (1 + df[t])) + 1 for t in sorted(df)]
        return self

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not self.vocab:
            raise RuntimeError("TfidfEmbedder.fit() must be called before embed()")
        out = []
        for text in texts:
            vector = [0.0] * len(self.vocab)
            for term, count in Counter(tokenize(text)).items():
                if term in self.vocab:
                    i = self.vocab[term]
                    vector[i] = (1 + math.log(count)) * self.idf[i]
            out.append(l2_normalize(vector))
        return out


@dataclass
class Record:
    id: str
    text: str
    vector: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    record: Record
    score: float


class VectorStore:
    def __init__(self) -> None:
        self.records: list[Record] = []
        self._ids: set[str] = set()

    def __len__(self) -> int:
        return len(self.records)

    def add(self, record: Record) -> None:
        if record.id in self._ids:
            raise ValueError(f"duplicate record id {record.id!r}")
        self._ids.add(record.id)
        self.records.append(record)

    def add_many(self, records: Iterable[Record]) -> None:
        for record in records:
            self.add(record)

    def search(
        self,
        vector: Sequence[float],
        k: int = 4,
        *,
        where: dict[str, Any] | None = None,
        min_score: float = 0.0,
    ) -> list[SearchHit]:
        hits = []
        for record in self.records:
            if where and any(record.metadata.get(key) != val for key, val in where.items()):
                continue
            score = cosine(vector, record.vector)
            if score > min_score:
                hits.append(SearchHit(record, score))
        hits.sort(key=lambda h: (-h.score, h.record.id))
        return hits[:k]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps([asdict(r) for r in self.records]), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> VectorStore:
        store = cls()
        store.add_many(Record(**r) for r in json.loads(Path(path).read_text(encoding="utf-8")))
        return store


@dataclass
class Section:
    doc_id: str
    headings: list[str]
    text: str

    @property
    def title(self) -> str:
        return " > ".join(self.headings) if self.headings else self.doc_id


_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def split_markdown_sections(text: str, doc_id: str) -> list[Section]:
    """Split markdown into sections, remembering the heading path of each."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append(Section(doc_id, [h for _, h in stack], content))
        body.clear()

    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2)))
        else:
            body.append(line)
    flush()
    return sections


class KnowledgeBase:
    """Markdown documents split by heading and indexed for semantic search."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.store = VectorStore()

    @classmethod
    def from_folder(cls, folder: str | Path, pattern: str = "*.md") -> KnowledgeBase:
        kb = cls()
        for path in sorted(Path(folder).glob(pattern)):
            kb.add_document(path.stem, path.read_text(encoding="utf-8"))
        return kb

    def add_document(self, doc_id: str, text: str) -> int:
        sections = split_markdown_sections(text, doc_id)
        vectors = self.embedder.embed([f"{s.title}\n{s.text}" for s in sections])
        for i, (section, vector) in enumerate(zip(sections, vectors, strict=True)):
            self.store.add(
                Record(
                    f"{doc_id}#{i}",
                    section.text,
                    vector,
                    {"doc_id": doc_id, "title": section.title},
                )
            )
        return len(sections)

    def search(self, query: str, k: int = 3, min_score: float = 0.0) -> list[SearchHit]:
        return self.store.search(self.embedder.embed([query])[0], k, min_score=min_score)
