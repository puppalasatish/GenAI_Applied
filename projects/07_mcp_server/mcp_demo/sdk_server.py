"""The same notes server written with the official MCP Python SDK.

Requires the optional extra:  pip install -e ".[mcp]"
Run as an MCP stdio server:   python -m mcp_demo.sdk_server   (from projects/07_mcp_server)

Comparing this file with server.py + protocol.py shows what the SDK takes care of:
schema generation, the handshake, transports and result wrapping.
"""

from __future__ import annotations

import json
from typing import Any

from mcp_demo.domain import NotesStore, kb_documents, word_count


def _server_class() -> Any:
    try:  # SDK 2.x
        from mcp.server.mcpserver import MCPServer

        return MCPServer
    except ImportError:  # SDK 1.x
        from mcp.server.fastmcp import FastMCP

        return FastMCP


def build_sdk_server(store: NotesStore | None = None) -> Any:
    store = store or NotesStore()
    server = _server_class()("nimbus-notes-sdk")

    @server.tool()
    def add_note(title: str, body: str, tags: list[str] | None = None) -> dict:
        """Save a new note."""
        note = store.add(title, body, tags)
        return {"id": note.id, "title": note.title}

    @server.tool()
    def search_notes(query: str, limit: int = 5) -> list[dict]:
        """Find notes whose title, body or tags share words with the query."""
        return [{"id": n.id, "title": n.title, "body": n.body} for n in store.search(query, limit)]

    @server.tool()
    def count_words(text: str) -> dict:
        """Count words, characters and unique words in a piece of text."""
        return word_count(text)

    @server.resource("notes://all")
    def all_notes() -> str:
        """Every saved note as JSON."""
        return json.dumps([n.__dict__ for n in store.notes])

    docs = kb_documents()

    @server.resource("kb://{doc_id}")
    def kb_article(doc_id: str) -> str:
        """A help-centre article by id, e.g. kb://billing."""
        if doc_id not in docs:
            raise ValueError(f"unknown article {doc_id}")
        return docs[doc_id].read_text(encoding="utf-8")

    return server


if __name__ == "__main__":
    build_sdk_server().run(transport="stdio")
