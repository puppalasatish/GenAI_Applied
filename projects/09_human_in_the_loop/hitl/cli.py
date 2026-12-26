"""Command-line reviewer console. State lives in projects/09_human_in_the_loop/.state/.

python -m hitl.cli start "Please refund 480 USD for ORD-20481"
python -m hitl.cli list
python -m hitl.cli show <run_id>
python -m hitl.cli approve <run_id> --reviewer sam
python -m hitl.cli reject <run_id> --note "outside the refund window"
python -m hitl.cli edit <run_id> --amount 240
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genai_kit import LLMClient, ScriptedProvider, get_provider
from hitl.billing import Billing
from hitl.mock_llm import billing_brain
from hitl.store import CheckpointStore, RunState, Status
from hitl.workflow import ApprovalPolicy, ApprovalWorkflow, Decision, small_refunds

DEFAULT_DB = Path(__file__).resolve().parents[1] / ".state" / "hitl.sqlite"


def build(db: Path, limit: float = 25.0) -> ApprovalWorkflow:
    client = LLMClient(get_provider(ScriptedProvider(handler=billing_brain)))
    policy = ApprovalPolicy(auto_approve=small_refunds(limit))
    return ApprovalWorkflow(client, Billing().registry, CheckpointStore(db), policy)


def describe(run: RunState) -> str:
    lines = [f"run {run.id}: {run.status}"]
    if run.status is Status.AWAITING_APPROVAL and run.pending:
        args = json.dumps(run.pending["arguments"])
        lines.append(f"  waiting for approval: {run.pending['name']}({args})")
    if run.answer:
        lines.append(f"  answer: {run.answer}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Review paused agent actions.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("start").add_argument("request")
    sub.add_parser("list")
    for name in ("show", "approve", "reject", "edit"):
        p = sub.add_parser(name)
        p.add_argument("run_id")
        p.add_argument("--reviewer", default="reviewer")
        p.add_argument("--note", default="")
        if name == "edit":
            p.add_argument("--amount", type=float, required=True)
    args = parser.parse_args(argv)

    workflow = build(args.db)
    if args.cmd == "start":
        print(describe(workflow.start(args.request)))
    elif args.cmd == "list":
        for run_id, status, updated in workflow.store.list():
            print(f"{run_id}  {status:<18} {updated}")
    elif args.cmd == "show":
        run = workflow.store.load(args.run_id)
        print(describe(run))
        for entry in run.audit:
            print("  audit:", json.dumps(entry))
    else:
        edited = None
        if args.cmd == "edit":
            edited = {
                **workflow.store.load(args.run_id).pending["arguments"],
                "amount_usd": args.amount,
            }
        decision = Decision(args.cmd, args.reviewer, args.note, edited)
        print(describe(workflow.resume(args.run_id, decision)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
