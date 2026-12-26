from __future__ import annotations

import json

import pytest
from multi_agent.agents import (
    Critic,
    MathWorker,
    Plan,
    ResearchWorker,
    Step,
    StepResult,
    numbers_missing,
    safe_eval,
)
from multi_agent.mock_llm import multi_agent_brain
from multi_agent.orchestrator import Dispatcher, Orchestrator, RouterDispatcher
from pydantic import ValidationError

from genai_kit import LLMClient, ScriptedProvider
from genai_kit.paths import HELPDESK_KB
from genai_kit.providers.mock import system_text
from genai_kit.retrieval import KnowledgeBase

GOAL = "Brief me on the Plus and Team plans, the refund rules and (5 * 8 * 12 - 5 * 40)."


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    return KnowledgeBase.from_folder(HELPDESK_KB)


def test_plan_validation_rejects_duplicates_and_unknown_workers():
    with pytest.raises(ValidationError):
        Plan(goal="g", steps=[Step(id=1, worker="math", task="1+1")] * 2)
    with pytest.raises(ValidationError):
        Step(id=1, worker="shell", task="rm -rf")


def test_safe_eval_blocks_code():
    assert safe_eval("5 * 8 * 12 - 5 * 40") == 280
    with pytest.raises(ValueError):
        safe_eval("__import__('os').getcwd()")
    bad = MathWorker().run(Step(id=1, worker="math", task="1 / 0"), {})
    assert not bad.ok


def test_research_worker_uses_title_boost(kb):
    result = ResearchWorker(kb).run(
        Step(id=1, worker="research", task="What does the Team plan include and cost?"), {}
    )
    assert result.source == "Plans and Pricing > Team plan"


def test_dispatcher_reports_missing_worker():
    result = Dispatcher({}).run(Step(id=1, worker="math", task="1+1"), {})
    assert not result.ok and "no worker" in result.output


def test_numbers_missing_is_exact():
    step = Step(id=4, worker="math", task="2*140")
    results = [StepResult(step, "2*140 = 280")]
    assert numbers_missing("The difference is 280 USD.", results) == []
    assert numbers_missing("The difference is 2800 USD.", results)


def test_orchestrator_revises_until_critic_approves(kb):
    client = LLMClient(ScriptedProvider(handler=multi_agent_brain))
    report = Orchestrator(client, kb).run(GOAL)
    assert [s.worker for s in report.plan.steps] == ["research"] * 3 + ["math"]
    assert len(report.drafts) == 2
    assert not report.reviews[0].approved and report.approved
    assert "280" in report.final and "Sources:" in report.final
    assert client.tracer.find("critique.round2")


def test_critic_deterministic_check_overrides_model(kb):
    approve = json.dumps({"approved": True, "issues": []})
    critic = Critic(LLMClient(ScriptedProvider(default=approve)))
    results = [StepResult(Step(id=1, worker="math", task="2+2"), "2+2 = 4")]
    review = critic.review("goal", "No numbers here. Sources: x", results)
    assert not review.approved and "4" in review.issues[0]


def test_revision_loop_is_bounded(kb):
    def stubborn(messages, tools):
        if "You are the critic" in system_text(messages):
            return json.dumps({"approved": False, "issues": ["never good enough"]})
        return multi_agent_brain(messages, tools)

    report = Orchestrator(LLMClient(ScriptedProvider(handler=stubborn)), kb, max_revisions=1).run(
        GOAL
    )
    assert len(report.drafts) == 2 and not report.approved


def test_router_dispatcher_single_hop(kb):
    router = RouterDispatcher(kb)
    assert router.handle("What is 12 * 4 + 2?").output.endswith("= 50")
    assert router.handle("How often do notes sync?").source.startswith("Sync")
