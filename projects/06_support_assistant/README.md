# 06 - Customer-support assistant

**Problem.** A help-desk assistant has to do several different jobs: answer product questions from
documentation, look up orders, apply a refund policy correctly, and know when to hand over to a
person. One big prompt with every tool attached handles all of these poorly and is hard to test.

**Technique.** *Route first, then run a small explicit workflow per route.*

```mermaid
flowchart LR
    U[Customer message] --> P{Waiting for<br/>an order id?}
    P -- yes, id given --> W
    P -- no --> R[Router<br/>LLM + keyword fallback]
    R -->|faq| F[KB search -> grounded answer<br/>-> citation check]
    R -->|order_status / refund| W[Order workflow<br/>lookup_order, check_refund_eligibility]
    R -->|human| T[create_ticket high]
    R -->|smalltalk| S[Canned reply]
    F -- low score / no valid citation --> T2[create_ticket low]
```

- **Router** (`router.py`): the LLM returns a validated `RouteDecision` (Pydantic). If it
  cannot produce valid JSON twice, a transparent keyword router takes over. An order id the
  model "extracted" but which is not in the message is thrown away.
- **Code owns control flow, the model owns language.** Refund eligibility is a plain Python
  function following the written policy (14 days for annual plans, no refunds for monthly).
  The model never decides whether money is returned.
- **Slot filling.** "Where is my order?" stores a pending workflow in the session; the next
  message containing an order id resumes it.
- **Grounded FAQ with an exit.** Answers must cite a retrieved help article. No hits above a
  score threshold, an "I don't know", or an answer without valid citations all lead to a ticket
  rather than a guess.
- Tools live in a `ToolRegistry` (from `genai_kit`), so the same functions could be handed to
  a tool-calling model later without rewriting them.

## Run

```bash
python projects/06_support_assistant/demo.py
pytest projects/06_support_assistant
```

```
Customer: Where is my order?
Assistant [order_status]: Could you share your order number? It starts with ORD and five digits.

Customer: Sure, it's ORD-45210
Assistant [order_status]: Order ORD-45210 (Physical gift card) is shipped.
  (tools: lookup_order)

Customer: Can I get a refund for ORD-12345?
Assistant [refund]: Good news: ORD-12345 qualifies for a refund (annual plan bought 6 days ago,
inside the 14-day window). I've opened T-0001 for the billing team.

Customer: Do you sell office chairs?
Assistant [faq]: I couldn't find that in our help articles. I've opened ticket T-0002 and
someone will follow up.
```

## Notes

- Orders, dates and the "today" date are fixed sample data so refund decisions are repeatable.
- The test suite includes a model that answers without citations; the assistant escalates
  instead of passing the unsupported answer on.
- Session memory keeps only the last four exchanges, which is enough for follow-ups and keeps
  prompts short.
