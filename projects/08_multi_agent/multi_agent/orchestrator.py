"""Two orchestration patterns: plan-execute-critique, and a single-hop router."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from genai_kit import LLMClient
from genai_kit.retrieval import KnowledgeBase
from multi_agent.agents import (
    Critic,
    MathWorker,
    Plan,
    Planner,
    ResearchWorker,
    Review,
    Step,
    StepResult,
    Writer,
)


class Worker(Protocol):
    def run(self, step: Step, context: dict[int, StepResult]) -> StepResult: ...


class Dispatcher:
    """Sends each step to the worker registered for it."""

    def __init__(self, workers: dict[str, Worker]) -> None:
        self.workers = workers

    def run(self, step: Step, context: dict[int, StepResult]) -> StepResult:
        worker = self.workers.get(step.worker)
        if worker is None:
            return StepResult(step, f"no worker named {step.worker!r}", ok=False)
        return worker.run(step, context)


@dataclass
class Report:
    goal: str
    plan: Plan
    results: list[StepResult]
    drafts: list[str] = field(default_factory=list)
    reviews: list[Review] = field(default_factory=list)

    @property
    def final(self) -> str:
        return self.drafts[-1] if self.drafts else ""

    @property
    def approved(self) -> bool:
        return bool(self.reviews) and self.reviews[-1].approved


class Orchestrator:
    """planner -> workers -> writer <-> critic (bounded revision loop)."""

    def __init__(self, client: LLMClient, kb: KnowledgeBase, max_revisions: int = 2) -> None:
        self.client = client
        self.planner = Planner(client)
        self.dispatcher = Dispatcher({"research": ResearchWorker(kb), "math": MathWorker()})
        self.writer = Writer(client)
        self.critic = Critic(client)
        self.max_revisions = max_revisions

    def run(self, goal: str) -> Report:
        tracer = self.client.tracer
        with tracer.span("orchestrator", goal=goal) as span:
            with tracer.span("plan"):
                plan = self.planner.plan(goal)
            context: dict[int, StepResult] = {}
            for step in plan.steps:
                with tracer.span(f"step{step.id}.{step.worker}") as s:
                    context[step.id] = self.dispatcher.run(step, context)
                    s.set(ok=context[step.id].ok)
            report = Report(goal, plan, list(context.values()))
            feedback: list[str] = []
            for round_no in range(1, self.max_revisions + 2):
                with tracer.span(f"write.round{round_no}"):
                    report.drafts.append(self.writer.write(goal, report.results, feedback))
                with tracer.span(f"critique.round{round_no}") as s:
                    review = self.critic.review(goal, report.final, report.results)
                    s.set(approved=review.approved, issues=len(review.issues))
                report.reviews.append(review)
                if review.approved:
                    break
                feedback = review.issues
            span.set(rounds=len(report.drafts), approved=report.approved)
        return report


_MATH = re.compile(r"^[\d\s.+\-*/()]+$")


class RouterDispatcher:
    """For simple requests a full plan is overkill: pick one worker and answer directly."""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.dispatcher = Dispatcher({"research": ResearchWorker(kb), "math": MathWorker()})

    def route(self, request: str) -> str:
        expression = request.lower().removeprefix("what is").strip(" ?")
        return "math" if _MATH.match(expression) else "research"

    def handle(self, request: str) -> StepResult:
        worker = self.route(request)
        task = request.lower().removeprefix("what is").strip(" ?") if worker == "math" else request
        return self.dispatcher.run(Step(id=1, worker=worker, task=task), {})
