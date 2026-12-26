from __future__ import annotations

import pytest
from hitl.billing import Billing
from hitl.cli import main as cli_main
from hitl.mock_llm import billing_brain
from hitl.store import CheckpointStore, ConcurrentUpdateError, RunState, Status
from hitl.workflow import (
    ApprovalPolicy,
    ApprovalWorkflow,
    Decision,
    RunNotWaitingError,
    small_refunds,
)

from genai_kit import LLMClient, ScriptedProvider

BIG = "Please refund 480 USD for ORD-20481"


def make(store: CheckpointStore, billing: Billing | None = None, limit: float = 25.0):
    billing = billing or Billing()
    client = LLMClient(ScriptedProvider(handler=billing_brain))
    policy = ApprovalPolicy(auto_approve=small_refunds(limit))
    return ApprovalWorkflow(client, billing.registry, store, policy), billing


def test_store_round_trip_and_optimistic_lock():
    store = CheckpointStore()
    run = RunState(id="r1", request="x")
    store.save(run)
    a, b = store.load("r1"), store.load("r1")
    a.status = Status.COMPLETED
    store.save(a)
    with pytest.raises(ConcurrentUpdateError):
        store.save(b)
    assert store.load("r1").status is Status.COMPLETED
    with pytest.raises(ConcurrentUpdateError):
        store.save(RunState(id="r1", request="duplicate"))


def test_small_refund_is_auto_approved():
    wf, billing = make(CheckpointStore())
    run = wf.start("Please refund 4 USD for ORD-31007")
    assert run.status is Status.COMPLETED
    assert billing.refunds[0]["amount_usd"] == 4


def test_large_refund_pauses_without_side_effects():
    wf, billing = make(CheckpointStore())
    run = wf.start(BIG)
    assert run.status is Status.AWAITING_APPROVAL
    assert run.pending["name"] == "issue_refund"
    assert billing.refunds == []


def test_approve_after_restart(tmp_path):
    db = tmp_path / "runs.sqlite"
    wf, _ = make(CheckpointStore(db))
    run_id = wf.start(BIG).id
    wf.store.close()

    wf2, billing = make(CheckpointStore(db))  # fresh process, same file
    run = wf2.resume(run_id, Decision("approve", "sam"))
    assert run.status is Status.COMPLETED
    assert billing.refunds[0]["amount_usd"] == 480
    assert [e["event"] for e in run.audit] == [
        "started",
        "tool",
        "paused",
        "approve",
        "tool",
        "completed",
    ]


def test_reject_is_explained_to_user():
    wf, billing = make(CheckpointStore())
    run_id = wf.start(BIG).id
    run = wf.resume(run_id, Decision("reject", "lee", "outside the window"))
    assert "not approved" in run.answer and "outside the window" in run.answer
    assert billing.refunds == []


def test_edit_runs_with_new_arguments_and_tool_validation_still_applies():
    wf, billing = make(CheckpointStore())
    run_id = wf.start(BIG).id
    args = {"order_id": "ORD-20481", "amount_usd": 9999.0, "reason": "typo"}
    run = wf.resume(run_id, Decision("edit", "sam", arguments=args))
    assert run.answer.startswith("The refund failed") and billing.refunds == []


def test_cannot_resume_twice():
    wf, _ = make(CheckpointStore())
    run_id = wf.start(BIG).id
    wf.resume(run_id, Decision("approve", "sam"))
    with pytest.raises(RunNotWaitingError):
        wf.resume(run_id, Decision("approve", "sam"))


def test_concurrent_resume_has_single_side_effect(tmp_path):
    db = tmp_path / "race.sqlite"
    wf_a, billing = make(CheckpointStore(db))
    run_id = wf_a.start(BIG).id
    wf_b, _ = make(CheckpointStore(db), billing)
    stale = wf_b.store.load(run_id)
    wf_a.resume(run_id, Decision("approve", "ana"))
    wf_b.store.load = lambda _id: stale  # simulate B having loaded before A saved
    with pytest.raises(ConcurrentUpdateError):
        wf_b.resume(run_id, Decision("approve", "ben"))
    assert len(billing.refunds) == 1


def test_cli_flow(tmp_path, capsys):
    db = str(tmp_path / "cli.sqlite")
    cli_main(["--db", db, "start", BIG])
    run_id = capsys.readouterr().out.split()[1].rstrip(":")
    cli_main(["--db", db, "edit", run_id, "--amount", "100"])
    assert "100 USD issued" in capsys.readouterr().out
    cli_main(["--db", db, "list"])
    assert "completed" in capsys.readouterr().out
