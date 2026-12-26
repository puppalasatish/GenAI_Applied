# Notes on harness design

By "harness" I mean all the code around a model call: what goes into the context, which tools
exist and how they are described, how outputs are checked, when to loop, when to stop, and what is
recorded. The model is one component; most of the behaviour I can actually control lives here.
These are the patterns this repository uses, with pointers to where each one is implemented.

## 1. Treat the context window as a budget

- Build prompts from templates with named slots, not string concatenation
  (`projects/03_prompt_patterns`).
- Decide what goes in by priority, and trim to a token budget with a stated order: system rules
  first, then the current question, then retrieved sources, then history (`03`, `11`).
- Pick few-shot examples per request (by similarity) instead of pasting a fixed list (`03`).
- Show the model only what it needs: the text-to-SQL prompt contains only allow-listed tables
  (`13`); the code explorer gives the model query tools rather than raw files (`12`).

## 2. Make outputs checkable

- Ask for structured output and validate it with Pydantic. On failure, send the validation errors
  back and retry a bounded number of times (`genai_kit.structured`, `01`, `02`).
- Add domain checks a schema can't express - line items summing to the total, numbers in an
  answer appearing in the sources, citation numbers pointing at real sources (`02`, `05`, `10`).
- Give the model an explicit way to say no (`I don't know...`, `CANNOT: ...`) and treat it as a
  normal outcome, not an error (`05`, `13`).

## 3. Tools are an API for a reader who guesses

- Generate tool schemas from type hints and docstrings so they cannot drift from the code
  (`genai_kit.tools`, `04`).
- Validate and coerce arguments before calling; return errors *as text the model can read* rather
  than raising, so it can correct itself (`04`).
- Bound every loop (`max_steps`) and say clearly when the bound is hit (`04`, `08`, `12`).
- Mark tools as sensitive and route them through a policy and, when needed, a person (`09`).

## 4. Layer the guardrails

A prompt instruction is a request, not a control. Where it matters there is a second layer that
does not depend on the model behaving:

| Risk | Prompt says | Code enforces |
|---|---|---|
| SQL writes / private tables | "read-only, only these tables" | static checks + read-only connection with an authorizer (`13`) |
| Refunds | "ask before refunding" | sensitive tool + approval policy + durable pause (`09`) |
| Ungrounded answers | "cite sources" | citation check, `grounded` flag computed in code (`05`, `11`) |
| Runaway agents | "stop when done" | step limits, revision limits, query time limits (`04`, `08`, `13`) |

## 5. Keep state outside the model

- Persist the whole run (messages, pending tool calls, audit log) so it can stop and resume in
  another process, possibly days later (`09`).
- Use optimistic version checks so two reviewers can't resume the same run twice (`09`).
- Keep session history bounded and only replay the last few turns (`11`).

## 6. Prefer deterministic paths when they work

- Answer with rules when they match and use a model only for the rest (`12`); keep a rule-based
  fallback for when the model's output fails validation (`06`).
- Skip the model call entirely when there is nothing to ground on (`11`).
- Use cheap metrics before an LLM judge, and measure how often the judge agrees with them (`10`).

## 7. Observe everything

- Every model call goes through `LLMClient`, which adds retries with backoff and jitter, a tracing
  span, token counts and an estimated cost (`genai_kit`).
- Spans nest (`agent.run` > `llm.chat` > tool calls) and can be rendered as a tree or exported to
  JSONL for later analysis.

## 8. Make it testable offline

Every project has a scripted "brain" that obeys the same contract as a real model prompted with
the same system message. That lets the tests exercise the real control flow - retries, tool
errors, approvals, regressions - deterministically, in seconds, without keys. The trade-off is
that the scripted brains are not smart; the evals (`10`) are the place to measure a real model.
