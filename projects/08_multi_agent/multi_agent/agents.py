"""Agents: a planner, three workers, a writer and a critic. Each one has one job."""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from genai_kit import LLMClient, Message
from genai_kit.retrieval import KnowledgeBase, SearchHit, tokenize
from genai_kit.structured import generate_structured

WorkerName = Literal["research", "math"]


class Step(BaseModel):
    id: int = Field(ge=1)
    worker: WorkerName
    task: str = Field(min_length=3)


class Plan(BaseModel):
    goal: str
    steps: list[Step] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def unique_ids(self) -> Plan:
        ids = [s.id for s in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("step ids must be unique")
        return self


class Review(BaseModel):
    approved: bool
    issues: list[str] = Field(default_factory=list)


@dataclass
class StepResult:
    step: Step
    output: str
    source: str | None = None
    ok: bool = True


PLANNER_SYSTEM = (
    "You are the planner. Break the goal into at most 8 steps. Use worker 'research' for "
    "facts from the help centre (one question per step) and 'math' for arithmetic (task is a "
    "plain expression). Do not write the final answer."
)
WRITER_SYSTEM = (
    "You are the writer. Using only the evidence, write a short briefing that answers the goal. "
    "Address every piece of reviewer feedback."
)
CRITIC_SYSTEM = (
    "You are the critic. Check the draft against the goal and evidence. Approve only if it is "
    "complete, uses the computed numbers and ends with a 'Sources:' line naming the articles."
)


class Planner:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def plan(self, goal: str) -> Plan:
        messages = [Message.system(PLANNER_SYSTEM), Message.user(f"Goal: {goal}")]
        return generate_structured(self.client, Plan, messages, label="planner").value


class ResearchWorker:
    """Answers one factual question from the knowledge base (retrieval, no generation).

    Takes the top few hits and boosts those whose section title shares words with the
    question: section titles are short, precise summaries and a cheap relevance signal.
    """

    def __init__(self, kb: KnowledgeBase, min_score: float = 0.1, title_boost: float = 0.1):
        self.kb = kb
        self.min_score = min_score
        self.title_boost = title_boost

    def run(self, step: Step, context: dict[int, StepResult]) -> StepResult:
        hits = self.kb.search(step.task, k=5, min_score=self.min_score)
        if not hits:
            return StepResult(step, "No relevant article found.", ok=False)
        terms = set(tokenize(step.task))

        def boosted(hit: SearchHit) -> float:
            title_terms = set(tokenize(hit.record.metadata["title"]))
            return hit.score + self.title_boost * len(terms & title_terms)

        record = max(hits, key=boosted).record
        return StepResult(step, record.text, source=record.metadata["title"])


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
}


def safe_eval(expression: str) -> float:
    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError(f"unsupported expression: {expression!r}")

    return walk(ast.parse(expression, mode="eval").body)


class MathWorker:
    def run(self, step: Step, context: dict[int, StepResult]) -> StepResult:
        try:
            value = safe_eval(step.task)
        except (ValueError, SyntaxError, ZeroDivisionError) as exc:
            return StepResult(step, f"could not compute: {exc}", ok=False)
        text = f"{value:g}" if isinstance(value, float) else str(value)
        return StepResult(step, f"{step.task} = {text}")


def format_evidence(results: list[StepResult]) -> str:
    lines = []
    for r in results:
        label = f"{r.step.worker} #{r.step.id}: {r.step.task}"
        source = f" (source: {r.source})" if r.source else ""
        lines.append(f"- {label}\n  {r.output}{source}")
    return "\n".join(lines)


class Writer:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def write(self, goal: str, results: list[StepResult], feedback: list[str]) -> str:
        prompt = f"Goal: {goal}\n\nEvidence:\n{format_evidence(results)}"
        if feedback:
            prompt += "\n\nReviewer feedback:\n" + "\n".join(f"- {f}" for f in feedback)
        messages = [Message.system(WRITER_SYSTEM), Message.user(prompt)]
        return self.client.chat(messages, label="writer").text


def numbers_missing(draft: str, results: list[StepResult]) -> list[str]:
    """Deterministic check: every computed number must appear in the draft."""
    missing = []
    for r in results:
        if r.step.worker == "math" and r.ok:
            value = r.output.rsplit("=", 1)[-1].strip()
            if not re.search(rf"(?<![\d.]){re.escape(value)}(?![\d])", draft.replace(",", "")):
                missing.append(f"the computed value {value} from step {r.step.id} is missing")
    return missing


class Critic:
    """Cheap deterministic checks first, then the model's judgement."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def review(self, goal: str, draft: str, results: list[StepResult]) -> Review:
        issues = numbers_missing(draft, results)
        prompt = f"Goal: {goal}\n\nEvidence:\n{format_evidence(results)}\n\nDraft:\n{draft}"
        messages = [Message.system(CRITIC_SYSTEM), Message.user(prompt)]
        verdict = generate_structured(self.client, Review, messages, label="critic").value
        issues += [i for i in verdict.issues if i not in issues]
        return Review(approved=verdict.approved and not issues, issues=issues)
