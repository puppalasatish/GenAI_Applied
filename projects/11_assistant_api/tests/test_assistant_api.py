import json

import pytest
from assistant_api.app import create_app, default_service
from assistant_api.service import AssistantService, SessionStore, Turn
from fastapi.testclient import TestClient

from genai_kit import LLMClient, ScriptedProvider
from genai_kit.grounding import IDK
from genai_kit.paths import HELPDESK_KB
from genai_kit.providers.base import ProviderError
from genai_kit.retrieval import KnowledgeBase


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase.from_folder(HELPDESK_KB)


@pytest.fixture
def api():
    return TestClient(create_app(default_service(), api_key=""))


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_health(api):
    response = api.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.headers["x-request-id"]


def test_chat_returns_grounded_answer_with_citations(api):
    response = api.post("/v1/chat", json={"message": "How much does the Plus plan cost?"})
    body = response.json()
    assert response.status_code == 200
    assert "4 USD" in body["answer"]
    assert body["grounded"] and body["citations"]
    assert body["citations"][0]["title"] == "Plans and Pricing > Plus plan"


def test_session_history_is_kept(api):
    first = api.post("/v1/chat", json={"message": "How often do notes sync?"}).json()
    sid = first["session_id"]
    api.post("/v1/chat", json={"message": "Which export formats exist?", "session_id": sid})
    turns = api.get(f"/v1/sessions/{sid}").json()["turns"]
    assert [t["question"] for t in turns] == [
        "How often do notes sync?",
        "Which export formats exist?",
    ]
    assert api.get("/v1/sessions/nope").status_code == 404


def test_streaming_sends_meta_tokens_done(api):
    with api.stream("POST", "/v1/chat/stream", json={"message": "How often do notes sync?"}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = parse_sse(r.read().decode())
    kinds = [e for e, _ in events]
    assert kinds[0] == "meta" and kinds[-1] == "done"
    assert kinds.count("token") > 1
    streamed = "".join(d["text"] for e, d in events if e == "token")
    assert events[-1][1]["answer"] == streamed.strip()
    assert "5 minutes" in streamed


def test_validation_errors(api):
    assert api.post("/v1/chat", json={"message": ""}).status_code == 422
    assert api.post("/v1/chat", json={"message": "hi", "session_id": "../etc"}).status_code == 422
    assert api.post("/v1/chat", json={"message": "x" * 2001}).status_code == 422


def test_api_key_required_when_configured():
    api = TestClient(create_app(default_service(), api_key="s3cret"))
    payload = {"message": "How often do notes sync?"}
    assert api.post("/v1/chat", json=payload).status_code == 401
    assert api.post("/v1/chat", json=payload, headers={"X-API-Key": "wrong"}).status_code == 401
    assert api.post("/v1/chat", json=payload, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert api.get("/health").status_code == 200  # health stays open for load balancers


def test_provider_failure_maps_to_502_without_details(kb):
    client = LLMClient(ScriptedProvider(script=[ProviderError("secret upstream detail")]))
    api = TestClient(create_app(AssistantService(kb, client), api_key=""))
    response = api.post("/v1/chat", json={"message": "How much does the Plus plan cost?"})
    assert response.status_code == 502
    assert "secret" not in response.text


def test_stream_reports_errors_in_band(kb):
    client = LLMClient(ScriptedProvider(script=[ProviderError("boom")]), retries=0)
    api = TestClient(create_app(AssistantService(kb, client), api_key=""))
    with api.stream("POST", "/v1/chat/stream", json={"message": "Plus plan price?"}) as r:
        events = parse_sse(r.read().decode())
    assert [e for e, _ in events] == ["meta", "error"]


def test_no_sources_means_idk_without_calling_the_model(kb):
    provider = ScriptedProvider(default="should not be used")
    service = AssistantService(kb, LLMClient(provider), min_score=0.99)
    result = service.answer("zzz qqq")
    assert result["answer"] == IDK and not result["grounded"]
    assert provider.calls == []


def test_session_store_is_bounded():
    store = SessionStore(max_sessions=2, max_turns=2)
    a, b = store.get_or_create("a"), store.get_or_create("b")
    store.get_or_create("c")
    assert store.get("a") is None and store.get("b") is b
    for i in range(3):
        store.append(b, Turn(str(i), "x"))
    assert [t.question for t in b.turns] == ["1", "2"]
    assert a.id == "a"
