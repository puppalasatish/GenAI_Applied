"""The notes server built on the stdlib protocol implementation.

Run as an MCP stdio server:  python -m mcp_demo.server   (from projects/07_mcp_server)
"""

from __future__ import annotations

import json
import os
from functools import partial

from mcp_demo.domain import NotesStore, kb_documents, word_count
from mcp_demo.protocol import MiniMCPServer


def build_server(store: NotesStore | None = None) -> MiniMCPServer:
    store = store or NotesStore(os.environ.get("NOTES_FILE") or None)
    server = MiniMCPServer("nimbus-notes")

    @server.tool
    def add_note(title: str, body: str, tags: list[str] | None = None) -> dict:
        """Save a new note.

        Args:
            title: Short title for the note.
            body: The note text.
            tags: Optional labels such as "billing".
        """
        note = store.add(title, body, tags)
        return {"id": note.id, "title": note.title}

    @server.tool
    def search_notes(query: str, limit: int = 5) -> list[dict]:
        """Find notes whose title, body or tags share words with the query.

        Args:
            query: Words to look for.
            limit: Maximum number of notes to return.
        """
        return [{"id": n.id, "title": n.title, "body": n.body} for n in store.search(query, limit)]

    @server.tool
    def count_words(text: str) -> dict:
        """Count words, characters and unique words in a piece of text.

        Args:
            text: The text to measure.
        """
        return word_count(text)

    @server.resource("notes://all", "All notes", "Every saved note as JSON", "application/json")
    def all_notes() -> str:
        return json.dumps([n.__dict__ for n in store.notes], indent=2)

    for doc_id, path in kb_documents().items():
        server.resource(f"kb://{doc_id}", f"Help: {doc_id}", f"Help-centre article '{doc_id}'")(
            partial(path.read_text, encoding="utf-8")
        )
    return server


if __name__ == "__main__":
    build_server().serve()
