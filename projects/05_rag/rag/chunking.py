"""Chunking strategies. Each returns Chunk objects with a stable id and a title."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from genai_kit.retrieval import split_markdown_sections


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str
    title: str


def _words_window(text: str, start: int, size: int) -> tuple[str, int]:
    """Slice [start, start+size) but end on a word boundary."""
    end = min(len(text), start + size)
    if end < len(text):
        space = text.rfind(" ", start, end)
        if space > start:
            end = space
    return text[start:end].strip(), end


def fixed_size(doc_id: str, text: str, size: int = 300, overlap: int = 60) -> list[Chunk]:
    """Sliding character window with overlap. Simple, layout-blind baseline."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    flat = " ".join(text.split())
    chunks, start, i = [], 0, 0
    while start < len(flat):
        piece, end = _words_window(flat, start, size)
        if piece:
            chunks.append(Chunk(f"{doc_id}:f{i}", doc_id, piece, doc_id))
            i += 1
        if end >= len(flat):
            break
        start = max(end - overlap, start + 1)
        if flat[start - 1] != " " and " " in flat[start:end]:
            start = flat.index(" ", start) + 1  # do not start mid-word
    return chunks


def sentence_pack(doc_id: str, text: str, max_chars: int = 300) -> list[Chunk]:
    """Greedily pack whole sentences up to max_chars. Never splits a sentence."""
    body = " ".join(line for line in text.splitlines() if not line.startswith("#"))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", " ".join(body.split())) if s]
    chunks: list[Chunk] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join([*current, sentence])) > max_chars:
            chunks.append(Chunk(f"{doc_id}:s{len(chunks)}", doc_id, " ".join(current), doc_id))
            current = []
        current.append(sentence)
    if current:
        chunks.append(Chunk(f"{doc_id}:s{len(chunks)}", doc_id, " ".join(current), doc_id))
    return chunks


def by_heading(doc_id: str, text: str) -> list[Chunk]:
    """One chunk per markdown section, titled with its heading path."""
    return [
        Chunk(f"{doc_id}:h{i}", doc_id, section.text, section.title)
        for i, section in enumerate(split_markdown_sections(text, doc_id))
    ]


CHUNKERS: dict[str, Callable[[str, str], list[Chunk]]] = {
    "fixed": fixed_size,
    "sentence": sentence_pack,
    "heading": by_heading,
}


def chunk_corpus(corpus: dict[str, str], strategy: str) -> list[Chunk]:
    chunker = CHUNKERS[strategy]
    return [chunk for doc_id, text in corpus.items() for chunk in chunker(doc_id, text)]
