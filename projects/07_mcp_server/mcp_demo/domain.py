"""The tools and resources the MCP servers expose. Plain Python, no protocol code here."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from genai_kit.paths import HELPDESK_KB
from genai_kit.retrieval import tokenize


@dataclass
class Note:
    id: int
    title: str
    body: str
    tags: list[str] = field(default_factory=list)


class NotesStore:
    """A tiny notes store. In memory by default, or persisted to a JSON file."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.notes: list[Note] = []
        if self.path and self.path.exists():
            self.notes = [Note(**n) for n in json.loads(self.path.read_text(encoding="utf-8"))]

    def _save(self) -> None:
        if self.path:
            data = json.dumps([asdict(n) for n in self.notes], indent=2)
            self.path.write_text(data, encoding="utf-8")

    def add(self, title: str, body: str, tags: list[str] | None = None) -> Note:
        if not title.strip():
            raise ValueError("title must not be empty")
        with self._lock:
            note = Note(len(self.notes) + 1, title.strip(), body.strip(), tags or [])
            self.notes.append(note)
            self._save()
        return note

    def search(self, query: str, limit: int = 5) -> list[Note]:
        terms = set(tokenize(query))
        scored = []
        for note in self.notes:
            words = set(tokenize(f"{note.title} {note.body} {' '.join(note.tags)}"))
            overlap = len(terms & words)
            if overlap:
                scored.append((overlap, -note.id, note))
        return [n for *_, n in sorted(scored, key=lambda x: x[:2], reverse=True)[:limit]]


def word_count(text: str) -> dict:
    words = text.split()
    return {"words": len(words), "characters": len(text), "unique_words": len(set(words))}


def kb_documents(folder: Path = HELPDESK_KB) -> dict[str, Path]:
    return {p.stem: p for p in sorted(folder.glob("*.md"))}
