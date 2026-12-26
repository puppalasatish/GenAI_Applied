from __future__ import annotations

import pytest
from support_assistant.assistant import Session, SupportAssistant
from support_assistant.backend import SupportBackend
from support_assistant.mock_llm import support_brain
from support_assistant.router import KeywordRouter, LLMRouter, Route, find_order_id

from genai_kit import LLMClient, ScriptedProvider
from genai_kit.paths import HELPDESK_KB
from genai_kit.retrieval import KnowledgeBase


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    return KnowledgeBase.from_folder(HELPDESK_KB)


def make(kb: KnowledgeBase, provider: ScriptedProvider | None = None) -> SupportAssistant:
    client = LLMClient(provider or ScriptedProvider(handler=support_brain))
    return SupportAssistant(client, kb)


@pytest.mark.parametrize(
    ("text", "route"),
    [
        ("Hello!", Route.SMALLTALK),
        ("Where is my order ORD-45210?", Route.ORDER_STATUS),
        ("I want my money back", Route.REFUND),
        ("Let me talk to a human", Route.HUMAN),
        ("How do I export a notebook?", Route.FAQ),
    ],
)
def test_keyword_router(text, route):
    assert KeywordRouter().route(text).route is route


def test_find_order_id_normalises():
    assert find_order_id("it is ord12345 I think") == "ORD-12345"
    assert find_order_id("no id here") is None


def test_llm_router_falls_back_on_garbage():
    router = LLMRouter(LLMClient(ScriptedProvider(default="not json at all")))
    assert router.route("refund ORD-12345 please").route is Route.REFUND
    assert router.fallbacks_used == 1


def test_llm_router_drops_hallucinated_order_id():
    reply = '{"route": "order_status", "order_id": "ORD-99999", "confidence": 0.8}'
    router = LLMRouter(LLMClient(ScriptedProvider(default=reply)))
    assert router.route("where is my order?").order_id is None


def test_refund_rules_follow_policy():
    backend = SupportBackend()
    assert backend.check_refund_eligibility("ORD-12345")["eligible"] is True
    assert backend.check_refund_eligibility("ORD-20481")["eligible"] is False
    assert "monthly" in backend.check_refund_eligibility("ORD-31007")["reason"]
    assert backend.registry.call("lookup_order", {"order_id": "ORD-00000"}).ok is False


def test_faq_answer_is_grounded(kb):
    reply = make(kb).handle(Session("t"), "How long is the password reset link valid?")
    assert reply.route is Route.FAQ
    assert "30 minutes" in reply.text
    assert reply.sources == ["Account > Reset your password"]
    assert not reply.escalated


def test_slot_filling_resumes_pending_workflow(kb):
    assistant, session = make(kb), Session("t")
    first = assistant.handle(session, "Where is my order?")
    assert "order number" in first.text and session.pending is Route.ORDER_STATUS
    second = assistant.handle(session, "it's ORD-45210")
    assert "shipped" in second.text and second.tools == ["lookup_order"]
    assert session.pending is None
    assert len(session.history) == 4


def test_eligible_refund_opens_ticket(kb):
    assistant = make(kb)
    reply = assistant.handle(Session("t"), "Can I get a refund for ORD-12345?")
    assert reply.tools == ["lookup_order", "check_refund_eligibility", "create_ticket"]
    assert assistant.backend.tickets[0].order_id == "ORD-12345"


def test_unknown_order_is_reported(kb):
    reply = make(kb).handle(Session("t"), "Where is ORD-00000?")
    assert "couldn't find order ORD-00000" in reply.text


def test_off_topic_and_human_requests_escalate(kb):
    assistant = make(kb)
    off = assistant.handle(Session("t"), "Do you sell office chairs?")
    human = assistant.handle(Session("t"), "I want to talk to a person")
    assert off.escalated and human.escalated
    assert [t.priority for t in assistant.backend.tickets] == ["low", "high"]


def test_uncited_model_answer_escalates(kb):
    def brain(messages, tools):
        if "Classify" in messages[0].content:
            return '{"route": "faq", "confidence": 0.9}'
        return "The reset link lasts about an hour."  # no citation -> not trusted

    reply = make(kb, ScriptedProvider(handler=brain)).handle(
        Session("t"), "How long is the password reset link valid?"
    )
    assert reply.escalated and "not confident" in reply.text
