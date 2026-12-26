"""An agent loop that pauses before sensitive tool calls and resumes after a human decision."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from genai_kit import LLMClient, Message, ToolCall
from genai_kit.tools import ToolRegistry
from hitl.store import CheckpointStore, RunState, Status

SYSTEM = (
    "You are a billing operations assistant. Use the tools. Refunds and account changes are "
    "reviewed by a person before they happen; if a reviewer rejects an action, explain that "
    "to the user and do not retry it."
)


class RunNotWaitingError(RuntimeError):
    pass


@dataclass
class Decision:
    action: Literal["approve", "reject", "edit"]
    reviewer: str
    note: str = ""
    arguments: dict[str, Any] | None = None  # replacement arguments for "edit"


@dataclass
class ApprovalPolicy:
    """Which calls need a human. Small refunds can be auto-approved."""

    auto_approve: Callable[[str, dict[str, Any]], bool] | None = None

    def needs_approval(self, registry: ToolRegistry, call: ToolCall) -> str | None:
        if call.name not in registry or not registry.get(call.name).sensitive:
            return None
        if self.auto_approve and self.auto_approve(call.name, call.arguments):
            return None
        return f"{call.name} is a sensitive action"


def small_refunds(limit_usd: float) -> Callable[[str, dict[str, Any]], bool]:
    def rule(name: str, args: dict[str, Any]) -> bool:
        try:
            return name == "issue_refund" and float(args.get("amount_usd", 0)) <= limit_usd
        except (TypeError, ValueError):
            return False

    return rule


class ApprovalWorkflow:
    def __init__(
        self,
        client: LLMClient,
        registry: ToolRegistry,
        store: CheckpointStore,
        policy: ApprovalPolicy | None = None,
        max_steps: int = 8,
    ) -> None:
        self.client = client
        self.registry = registry
        self.store = store
        self.policy = policy or ApprovalPolicy()
        self.max_steps = max_steps

    # -- public API -----------------------------------------------------------------------
    def start(self, request: str, run_id: str | None = None) -> RunState:
        run = RunState(id=run_id or uuid.uuid4().hex[:8], request=request)
        run.messages = [Message.system(SYSTEM).to_dict(), Message.user(request).to_dict()]
        self._audit(run, "started")
        self.store.save(run)
        return self._advance(run)

    def resume(self, run_id: str, decision: Decision) -> RunState:
        run = self.store.load(run_id)
        if run.status is not Status.AWAITING_APPROVAL or not run.pending:
            raise RunNotWaitingError(f"run {run_id} is {run.status}, not awaiting approval")
        pending = run.pending
        call = ToolCall(pending["id"], pending["name"], pending["arguments"])
        # Claim the run before doing anything irreversible: if two reviewers resume at once,
        # only one save succeeds and the other gets ConcurrentUpdateError before any side effect.
        run.pending = None
        run.status = Status.RUNNING
        self._audit(
            run, decision.action, tool=call.name, reviewer=decision.reviewer, note=decision.note
        )
        self.store.save(run)
        if decision.action == "reject":
            content = (
                f"ERROR: a human reviewer rejected this action. Reason: {decision.note or 'none'}"
            )
            run.messages.append(Message.tool(call.id, call.name, content).to_dict())
        else:
            if decision.action == "edit":
                call.arguments = dict(decision.arguments or {})
                self._audit(run, "edited", tool=call.name, arguments=call.arguments)
            self._execute(run, call)
        self.store.save(run)
        return self._advance(run)

    # -- internals --------------------------------------------------------------------------
    def _audit(self, run: RunState, event: str, **details: Any) -> None:
        run.audit.append({"event": event, **details})

    def _execute(self, run: RunState, call: ToolCall) -> None:
        with self.client.tracer.span(f"tool.{call.name}"):
            result = self.registry.call(call.name, call.arguments)
        run.messages.append(Message.tool(call.id, call.name, result.content).to_dict())
        self._audit(run, "tool", tool=call.name, ok=result.ok)

    def _advance(self, run: RunState) -> RunState:
        """Run queued calls, then the model, until done or a call needs approval."""
        for _ in range(self.max_steps):
            while run.remaining_calls:
                call = ToolCall(**run.remaining_calls.pop(0))
                reason = self.policy.needs_approval(self.registry, call)
                if reason:
                    run.pending = {**call.__dict__, "reason": reason}
                    run.status = Status.AWAITING_APPROVAL
                    self._audit(run, "paused", tool=call.name, arguments=call.arguments)
                    self.store.save(run)
                    return run
                self._execute(run, call)
            messages = [Message.from_dict(m) for m in run.messages]
            completion = self.client.chat(messages, tools=self.registry.schemas(), label="hitl")
            run.messages.append(completion.to_message().to_dict())
            if not completion.tool_calls:
                run.answer = completion.text
                run.status = Status.COMPLETED
                self._audit(run, "completed")
                self.store.save(run)
                return run
            run.remaining_calls = [c.__dict__ for c in completion.tool_calls]
            self.store.save(run)
        run.status = Status.FAILED
        run.answer = "Stopped: too many steps."
        self._audit(run, "failed", reason="max_steps")
        self.store.save(run)
        return run
