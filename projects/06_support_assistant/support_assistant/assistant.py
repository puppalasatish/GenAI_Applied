"""The support assistant: route, then run a small, explicit workflow per route."""

from __future__ import annotations

from dataclasses import dataclass, field

from genai_kit import LLMClient, Message
from genai_kit.grounding import IDK, Passage, build_grounded_messages, check_citations
from genai_kit.retrieval import KnowledgeBase
from support_assistant.backend import SupportBackend
from support_assistant.router import KeywordRouter, LLMRouter, Route, find_order_id

ASK_ORDER_ID = "Could you share your order number? It starts with ORD and five digits."


@dataclass
class Session:
    id: str
    history: list[Message] = field(default_factory=list)
    pending: Route | None = None  # a workflow waiting for an order id

    def remember(self, user: str, reply: str) -> None:
        self.history += [Message.user(user), Message.assistant(reply)]
        self.history = self.history[-8:]  # short memory keeps prompts small


@dataclass
class Reply:
    text: str
    route: Route
    sources: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    ticket_id: str | None = None

    @property
    def escalated(self) -> bool:
        return self.ticket_id is not None


class SupportAssistant:
    def __init__(
        self,
        client: LLMClient,
        kb: KnowledgeBase,
        backend: SupportBackend | None = None,
        router: KeywordRouter | LLMRouter | None = None,
        min_kb_score: float = 0.15,
    ) -> None:
        self.client = client
        self.kb = kb
        self.backend = backend or SupportBackend()
        self.router = router or LLMRouter(client)
        self.min_kb_score = min_kb_score

    def handle(self, session: Session, text: str) -> Reply:
        with self.client.tracer.span("support.turn", session=session.id) as span:
            reply = self._dispatch(session, text)
            span.set(route=str(reply.route), tools=reply.tools, ticket=reply.ticket_id)
        session.remember(text, reply.text)
        return reply

    def _dispatch(self, session: Session, text: str) -> Reply:
        order_id = find_order_id(text)
        if session.pending and order_id:  # slot filled: resume the waiting workflow
            route, session.pending = session.pending, None
            return self._order_workflow(route, order_id)
        decision = self.router.route(text)
        session.pending = None
        if decision.route in (Route.ORDER_STATUS, Route.REFUND):
            if not (decision.order_id or order_id):
                session.pending = decision.route
                return Reply(ASK_ORDER_ID, decision.route)
            return self._order_workflow(decision.route, decision.order_id or order_id or "")
        if decision.route is Route.HUMAN:
            return self._escalate(text, "high", "Of course, I'll hand this to a member of our team")
        if decision.route is Route.SMALLTALK:
            return Reply(
                "Hello! I can help with plans, billing, sync, orders and refunds.", Route.SMALLTALK
            )
        return self._faq(session, text)

    def _tool(self, reply_tools: list[str], name: str, **args: object) -> dict | None:
        result = self.backend.registry.call(name, dict(args))
        reply_tools.append(name)
        return result.value if result.ok else None

    def _order_workflow(self, route: Route, order_id: str) -> Reply:
        tools: list[str] = []
        order = self._tool(tools, "lookup_order", order_id=order_id)
        if order is None:
            return Reply(
                f"I couldn't find order {order_id}. Please check the number.", route, tools=tools
            )
        if route is Route.ORDER_STATUS:
            text = f"Order {order['order_id']} ({order['item']}) is {order['status']}."
            return Reply(text, route, tools=tools)
        verdict = self._tool(tools, "check_refund_eligibility", order_id=order_id) or {}
        if verdict.get("eligible"):
            ticket = self._tool(
                tools, "create_ticket", summary=f"Refund approved: {order_id}", order_id=order_id
            )
            text = (
                f"Good news: {order_id} qualifies for a refund ({verdict['reason']}). "
                f"I've opened {ticket['ticket_id']} for the billing team."
            )
            return Reply(text, route, tools=tools, ticket_id=ticket["ticket_id"])
        return Reply(
            f"{order_id} can't be refunded: {verdict.get('reason', 'unknown')}.", route, tools=tools
        )

    def _faq(self, session: Session, text: str) -> Reply:
        hits = self.kb.search(text, k=3, min_score=self.min_kb_score)
        if not hits:
            return self._escalate(text, "low", "I couldn't find that in our help articles")
        passages = [Passage(h.record.text, h.record.metadata["title"], h.record.id) for h in hits]
        messages = build_grounded_messages(text, passages, history=session.history)
        answer = self.client.chat(messages, label="support.faq").text
        valid, invalid = check_citations(answer, len(passages))
        if answer.strip() == IDK or not valid or invalid:
            return self._escalate(text, "low", "I'm not confident I can answer that")
        sources = [passages[n - 1].title for n in valid]
        return Reply(answer, Route.FAQ, sources=sources)

    def _escalate(self, text: str, priority: str, opener: str) -> Reply:
        tools: list[str] = []
        ticket = self._tool(tools, "create_ticket", summary=text[:120], priority=priority)
        route = Route.HUMAN if priority == "high" else Route.FAQ
        message = f"{opener}. I've opened ticket {ticket['ticket_id']} and someone will follow up."
        return Reply(message, route, tools=tools, ticket_id=ticket["ticket_id"])
