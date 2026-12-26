# 08 - Multi-agent orchestration

**Problem.** Some requests need several kinds of work: looking facts up, calculating, writing,
and checking the result. A single prompt can do all of it, but it is hard to see which part
failed, and nothing double-checks the output.

**Technique.** Split the work into roles with narrow jobs and explicit hand-offs:

```mermaid
flowchart LR
    G[Goal] --> P[Planner<br/>structured Plan]
    P --> D{Dispatcher}
    D -->|research| R[Research worker<br/>KB retrieval]
    D -->|math| M[Math worker<br/>safe AST eval]
    R --> W[Writer]
    M --> W
    W --> C[Critic<br/>deterministic checks + model review]
    C -- issues --> W
    C -- approved --> F[Final briefing]
```

- **Planner** returns a `Plan` validated by Pydantic (unique step ids, only known worker
  names, at most 8 steps). A plan that names a non-existent worker never runs.
- **Workers are mostly not LLMs.** Research is retrieval with a title boost; maths is a safe
  AST evaluator. Using a model only where language is needed keeps the system cheaper and
  easier to test.
- **Critic = code + model.** A deterministic check confirms every computed number appears in
  the draft; the model reviews completeness and sourcing. The code check can veto an approval.
- **Bounded revision loop.** Writer and critic go back and forth at most `max_revisions` times;
  the report records every draft and review, and each step appears in the trace.
- **RouterDispatcher** is the lighter pattern: one routing decision, one worker, no plan. For
  "What is 12 * 4 + 2?" the full team would be wasted effort.

## Run

```bash
python projects/08_multi_agent/demo.py
pytest projects/08_multi_agent
```

```
Plan:
  1. [research] What does the Plus plan include and cost?
  2. [research] What does the Team plan include and cost?
  3. [research] What are the refund rules for subscriptions?
  4. [math] 5 * 8 * 12 - 5 * 40

--- Draft 1 (changes requested: add a 'Sources:' line naming the help articles used)
...
--- Draft 2 (approved)
Briefing:
- The Plus plan costs 4 USD per user per month ... or 40 USD per user per year ...
- The Team plan costs 8 USD per seat per month and requires at least 3 seats. ...
- Annual subscriptions can be refunded in full within 14 days of purchase. ...
- Calculation: 5 * 8 * 12 - 5 * 40 = 280.
Sources: Plans and Pricing > Plus plan; Plans and Pricing > Team plan; Billing > Refunds
```

## Notes

- Before adding the title boost, the research step for the Team plan returned the *Free* plan
  section (both mention prices and what they include). The trace made this easy to spot because
  each step's input and output is recorded separately, which is the main practical benefit
  of splitting the work.
- The offline planner recognises a fixed set of topics and parenthesised arithmetic; a real
  model would plan freely, which is why the plan is validated before anything runs.
- Multi-agent setups multiply LLM calls. Here the offline run makes 5 calls; with a real model
  I would track cost per role with `genai_kit.CostTracker` and set a budget.
