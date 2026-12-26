# 01 - Structured output

**Problem.** Downstream code needs typed data, but a model returns text. Replies arrive wrapped in
markdown fences, surrounded by chatty prose, with a missing field, an enum in the wrong case or a
number out of range.

**Technique.** Describe the target with a Pydantic model, put its JSON schema in the prompt,
extract JSON tolerantly, validate, and on failure send the *specific* validation errors back to the
model and retry (bounded). Cheap fixes (enum casing, whitespace) are handled in the model itself
with `BeforeValidator`s so they never cost a retry.

```
ticket text -> [schema in system prompt] -> LLM -> extract_json -> model_validate
                                             ^                         |
                                             +--- "priority: Field required" (retry)
```

## Run

```bash
python projects/01_structured_output/demo.py
pytest projects/01_structured_output
```

Offline, the first reply is intentionally broken so you can watch the repair step. Output (trimmed):

```
Ticket: I was charged twice for my Plus subscription this month. This is unacceptable.
  attempt rejected -> - priority: Field required
  {"category":"billing","priority":"high",...}

case                     naive  tolerant    repair
markdown fence            FAIL        ok        ok
missing field             FAIL      FAIL        ok
trailing comma            FAIL      FAIL        ok
success                    2/8       4/8       8/8
```

## Files

| File | Purpose |
|---|---|
| `structured_output/models.py` | `TicketTriage` model with enums, ranges, `extra="forbid"` and normalisers |
| `structured_output/strategies.py` | Naive vs tolerant vs repair, measured on eight realistic failure modes |
| `structured_output/mock_llm.py` | Rule-based scripted brain used offline |
| `../../genai_kit/structured.py` | The reusable `generate_structured` loop (shared with project 02) |

## Notes

- Keep repair prompts short and concrete (`- sentiment: Input should be less than or equal to 1`).
  Re-sending the whole schema again adds tokens without helping much.
- `json_mode=True` is passed to providers that support it; validation still runs because JSON
  mode guarantees syntax, not schema.
- Cap the retries. A model that fails three times in a row usually needs a better prompt, not a
  fourth attempt.
