# 09 - Human-in-the-loop approvals

**Problem.** Some agent actions should not happen without a person agreeing: refunds, account
changes, anything irreversible. The approval might come minutes or days later, from someone
else, after the process has restarted.

**Technique.** Make the agent loop *interruptible* and its state *durable*.

```mermaid
sequenceDiagram
    participant U as User
    participant W as Workflow
    participant DB as SQLite checkpoint
    participant R as Reviewer
    U->>W: "Refund 480 USD for ORD-20481"
    W->>W: model -> lookup_order (safe, runs)
    W->>W: model -> issue_refund (sensitive)
    W->>DB: save state, status = awaiting_approval
    Note over W,DB: process can stop here
    R->>W: resume(run_id, approve / reject / edit)
    W->>DB: claim run (version check)
    W->>W: run or skip the tool, continue the loop
    W->>DB: save, status = completed
```

- **Policy decides what needs a person.** Tools are registered with `sensitive=True`;
  `ApprovalPolicy` can auto-approve low-risk cases (refunds up to 25 USD here).
- **Everything needed to continue is in the checkpoint**: messages (serialised with
  `Message.to_dict`), queued tool calls, the pending call and an audit log. Nothing lives
  only in memory.
- **Three decisions.** *Approve* runs the call as proposed; *edit* runs it with the
  reviewer's arguments (still validated by the tool); *reject* gives the model a tool result
  explaining the refusal, so it can tell the user instead of retrying.
- **Safe resumption.** Each save checks a version number (optimistic locking). The run is
  claimed *before* the tool executes, so two reviewers clicking "approve" at the same time
  cause one refund, not two. Resuming a finished run raises `RunNotWaitingError`.

## Run

```bash
python projects/09_human_in_the_loop/demo.py
pytest projects/09_human_in_the_loop
```

```
2) Large refunds pause for review
run big: awaiting_approval
  waiting for approval: issue_refund({"order_id": "ORD-20481", "amount_usd": 480.0, ...})

-- process restarts: a new workflow object reads the same SQLite file --

3) Reviewer edits the amount, then approves; another rejects
run big: completed
  answer: Refund RF-001 of 240 USD issued for ORD-20481.
run dup: completed
  answer: The refund for ORD-12345 was not approved by the reviewer (already refunded last week).

5) Two reviewers racing on the same run: only one wins
   ConcurrentUpdateError: run race was modified by someone else
```

There is also a small reviewer console:

```bash
cd projects/09_human_in_the_loop
python -m hitl.cli start "Please refund 480 USD for ORD-20481"
python -m hitl.cli list
python -m hitl.cli edit <run_id> --amount 240 --reviewer sam
python -m hitl.cli show <run_id>
```

State is written to `projects/09_human_in_the_loop/.state/` (git-ignored).

## Notes

- I kept the approval check in the workflow, not in the prompt. A prompt saying "ask before
  refunding" is a request to the model; the policy check is a guarantee.
- The audit trail records who decided what and with which arguments, which matters as much
  as the pause itself.
- A production version would add timeouts for runs that wait too long, notifications to
  reviewers, and per-reviewer permissions.
