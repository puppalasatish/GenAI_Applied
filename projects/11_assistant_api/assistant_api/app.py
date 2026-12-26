"""FastAPI app exposing the help-desk assistant, with Server-Sent Events streaming.

Run:  uvicorn assistant_api.app:app --reload   (from projects/11_assistant_api)
"""

from __future__ import annotations

import json
import os
import secrets
import time
import uuid
from collections.abc import Iterator

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from assistant_api.service import AssistantService
from genai_kit import LLMClient, ScriptedProvider, get_logger, get_provider
from genai_kit.grounding import extractive_answer_handler
from genai_kit.paths import HELPDESK_KB
from genai_kit.providers.base import ProviderError, TransientLLMError
from genai_kit.retrieval import KnowledgeBase

log = get_logger("assistant_api")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class Citation(BaseModel):
    n: int
    title: str
    id: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[Citation]
    invalid_citations: list[int]
    grounded: bool


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def default_service() -> AssistantService:
    client = LLMClient(get_provider(ScriptedProvider(handler=extractive_answer_handler)))
    return AssistantService(KnowledgeBase.from_folder(HELPDESK_KB), client)


def create_app(service: AssistantService | None = None, api_key: str | None = None) -> FastAPI:
    """`api_key` defaults to the ASSISTANT_API_KEY env var; if neither is set, auth is off."""
    service = service or default_service()
    api_key = api_key if api_key is not None else os.getenv("ASSISTANT_API_KEY")
    app = FastAPI(title="Help-desk assistant", version="0.1.0")
    app.state.service = service

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        if api_key and not (x_api_key and secrets.compare_digest(x_api_key, api_key)):
            raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        log.info(
            "%s %s -> %s in %.1f ms [%s]",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - start) * 1000,
            rid,
        )
        return response

    @app.exception_handler(TransientLLMError)
    @app.exception_handler(ProviderError)
    async def upstream_error(request: Request, exc: Exception) -> JSONResponse:
        # Do not leak provider details (they can contain request ids or prompt fragments).
        return JSONResponse(status_code=502, content={"detail": "model provider unavailable"})

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": service.client.model}

    @app.post("/v1/chat", response_model=ChatResponse, dependencies=[Depends(require_key)])
    def chat(body: ChatRequest) -> dict:
        return service.answer(body.message, body.session_id)

    @app.post("/v1/chat/stream", dependencies=[Depends(require_key)])
    def chat_stream(body: ChatRequest) -> StreamingResponse:
        def events() -> Iterator[str]:
            for event, data in service.stream(body.message, body.session_id):
                yield sse(event, data)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/v1/sessions/{session_id}", dependencies=[Depends(require_key)])
    def get_session(session_id: str) -> dict:
        session = service.sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="unknown session")
        return {
            "session_id": session.id,
            "turns": [{"question": t.question, "answer": t.answer} for t in session.turns],
        }

    @app.get("/v1/usage", dependencies=[Depends(require_key)])
    def usage() -> dict:
        cost = service.client.cost
        return {
            "calls": cost.calls,
            "tokens": cost.total_tokens,
            "estimated_cost_usd": round(cost.total_cost, 6),
        }

    return app


def __getattr__(name: str):
    # Lazy `app` for `uvicorn assistant_api.app:app`, so importing this module stays cheap.
    if name == "app":
        return create_app()
    raise AttributeError(name)
