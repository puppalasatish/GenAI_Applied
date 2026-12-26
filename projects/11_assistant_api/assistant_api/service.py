"""The assistant behind the API: retrieval + grounded answer + per-session history.

Kept free of FastAPI so it can be tested and reused without a web server.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from genai_kit import LLMClient, Message
from genai_kit.grounding import IDK, Passage, build_grounded_messages, check_citations
from genai_kit.retrieval import KnowledgeBase


@dataclass
class Turn:
    question: str
    answer: str


@dataclass
class Session:
    id: str
    turns: list[Turn] = field(default_factory=list)

    def history(self, last: int) -> list[Message]:
        messages: list[Message] = []
        for turn in self.turns[-last:]:
            messages += [Message.user(turn.question), Message.assistant(turn.answer)]
        return messages


class SessionStore:
    """In-memory, thread-safe, bounded (least recently used sessions are dropped).

    Good enough for one process; a real deployment would use Redis or a database.
    """

    def __init__(self, max_sessions: int = 1000, max_turns: int = 20) -> None:
        self.max_sessions = max_sessions
        self.max_turns = max_turns
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str | None) -> Session:
        with self._lock:
            if session_id and session_id in self._sessions:
                self._sessions.move_to_end(session_id)
                return self._sessions[session_id]
            session = Session(session_id or uuid.uuid4().hex[:12])
            self._sessions[session.id] = session
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
            return session

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            return self._sessions.get(session_id)

    def append(self, session: Session, turn: Turn) -> None:
        with self._lock:
            session.turns.append(turn)
            del session.turns[: -self.max_turns]


@dataclass
class Prepared:
    session: Session
    messages: list[Message]
    passages: list[Passage]


class AssistantService:
    def __init__(
        self,
        kb: KnowledgeBase,
        client: LLMClient,
        *,
        k: int = 3,
        min_score: float = 0.05,
        history_turns: int = 3,
        sessions: SessionStore | None = None,
    ) -> None:
        self.kb = kb
        self.client = client
        self.k = k
        self.min_score = min_score
        self.history_turns = history_turns
        self.sessions = sessions or SessionStore()

    def prepare(self, question: str, session_id: str | None = None) -> Prepared:
        session = self.sessions.get_or_create(session_id)
        hits = self.kb.search(question, k=self.k, min_score=self.min_score)
        passages = [Passage(h.record.text, h.record.metadata["title"], h.record.id) for h in hits]
        messages = build_grounded_messages(
            question, passages, history=session.history(self.history_turns)
        )
        return Prepared(session, messages, passages)

    def finish(self, prepared: Prepared, question: str, answer: str) -> dict[str, Any]:
        answer = answer.strip() or IDK
        valid, invalid = check_citations(answer, len(prepared.passages))
        self.sessions.append(prepared.session, Turn(question, answer))
        return {
            "session_id": prepared.session.id,
            "answer": answer,
            "citations": [
                {
                    "n": n,
                    "title": prepared.passages[n - 1].title,
                    "id": prepared.passages[n - 1].ref_id,
                }
                for n in valid
            ],
            "invalid_citations": invalid,
            "grounded": answer != IDK and bool(valid) and not invalid,
        }

    def answer(self, question: str, session_id: str | None = None) -> dict[str, Any]:
        prepared = self.prepare(question, session_id)
        if not prepared.passages:
            return self.finish(prepared, question, IDK)
        completion = self.client.chat(prepared.messages, label="api.answer")
        return self.finish(prepared, question, completion.text)

    def stream(self, question: str, session_id: str | None = None) -> Iterator[tuple[str, dict]]:
        """Yield (event, data) pairs: one `meta`, many `token`, then `done` (or `error`)."""
        prepared = self.prepare(question, session_id)
        yield (
            "meta",
            {
                "session_id": prepared.session.id,
                "sources": [{"n": i, "title": p.title} for i, p in enumerate(prepared.passages, 1)],
            },
        )
        pieces: list[str] = []
        try:
            if prepared.passages:
                for piece in self.client.stream(prepared.messages, label="api.stream"):
                    pieces.append(piece)
                    yield "token", {"text": piece}
            else:
                pieces.append(IDK)
                yield "token", {"text": IDK}
        except Exception as exc:  # the HTTP status is already sent; report in-band
            yield "error", {"message": f"generation failed: {type(exc).__name__}"}
            return
        yield "done", self.finish(prepared, question, "".join(pieces))
