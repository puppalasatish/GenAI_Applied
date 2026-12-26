"""Demo: a planner/worker/critic team writes a short briefing; a router handles quick asks.

Run:  python projects/08_multi_agent/demo.py
"""

from __future__ import annotations

from multi_agent.mock_llm import multi_agent_brain
from multi_agent.orchestrator import Orchestrator, RouterDispatcher

from genai_kit import LLMClient, ScriptedProvider, get_provider
from genai_kit.paths import HELPDESK_KB
from genai_kit.retrieval import KnowledgeBase

GOAL = (
    "Write a short briefing for a 5-person team choosing between the Plus and Team plans: "
    "what each includes, the yearly cost difference (5 * 8 * 12 - 5 * 40), "
    "and the refund rules."
)


def main() -> None:
    kb = KnowledgeBase.from_folder(HELPDESK_KB)
    client = LLMClient(get_provider(ScriptedProvider(handler=multi_agent_brain)))
    report = Orchestrator(client, kb).run(GOAL)

    print(f"Goal: {GOAL}\n\nPlan:")
    for step in report.plan.steps:
        print(f"  {step.id}. [{step.worker}] {step.task}")
    for i, (draft, review) in enumerate(zip(report.drafts, report.reviews, strict=True), 1):
        verdict = (
            "approved" if review.approved else "changes requested: " + "; ".join(review.issues)
        )
        print(f"\n--- Draft {i} ({verdict})\n{draft}")

    print("\nTrace:")
    print(client.tracer.render())

    router = RouterDispatcher(kb)
    print("\nRouter (single hop, no planning):")
    for request in ["What is 12 * 4 + 2?", "How often do notes sync?"]:
        result = router.handle(request)
        print(f"  {request} -> [{result.step.worker}] {result.output[:90]}")
    print(f"\n{client.cost.summary()}")


if __name__ == "__main__":
    main()
