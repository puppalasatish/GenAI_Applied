"""Demo: refunds that pause for a human, survive a restart, and resume.

Run:  python projects/09_human_in_the_loop/demo.py
"""

from __future__ import annotations

import json
from pathlib import Path

from hitl.cli import build, describe
from hitl.store import ConcurrentUpdateError
from hitl.workflow import Decision, RunNotWaitingError

DB = Path(__file__).parent / ".state" / "demo.sqlite"


def main() -> None:
    DB.unlink(missing_ok=True)

    print("1) Small refund, auto-approved by policy (limit 25 USD)")
    wf = build(DB)
    print(describe(wf.start("Please refund 4 USD for ORD-31007", run_id="small")))

    print("\n2) Large refunds pause for review")
    print(describe(wf.start("Please refund 480 USD for ORD-20481", run_id="big")))
    print(describe(wf.start("Refund 40 USD for ORD-12345, then I'll pay again", run_id="dup")))

    print("\n-- process restarts: a new workflow object reads the same SQLite file --")
    wf = build(DB)
    for run_id, status, _ in wf.store.list():
        print(f"   {run_id:<6} {status}")

    print("\n3) Reviewer edits the amount, then approves; another rejects")
    pending = wf.store.load("big").pending
    edited = {**pending["arguments"], "amount_usd": 240.0}
    print(describe(wf.resume("big", Decision("edit", "sam", "half refund agreed", edited))))
    print(describe(wf.resume("dup", Decision("reject", "lee", "already refunded last week"))))

    print("\n4) Resuming a finished run is refused")
    try:
        wf.resume("big", Decision("approve", "sam"))
    except RunNotWaitingError as exc:
        print(f"   {type(exc).__name__}: {exc}")

    print("\n5) Two reviewers racing on the same run: only one wins")
    wf.start("Please refund 480 USD for ORD-20481", run_id="race")
    reviewer_a, reviewer_b = build(DB), build(DB)
    stale = reviewer_b.store.load("race")
    reviewer_a.resume("race", Decision("approve", "ana"))
    try:
        reviewer_b.store.save(stale)
    except ConcurrentUpdateError as exc:
        print(f"   {type(exc).__name__}: {exc}")

    print("\nAudit trail for 'big':")
    for entry in wf.store.load("big").audit:
        print("  ", json.dumps(entry))


if __name__ == "__main__":
    main()
