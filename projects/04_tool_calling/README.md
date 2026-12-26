# 04 - Tool calling

**Problem.** Let a model use real functions (lookups, arithmetic, conversions) without
hand-writing JSON schemas, and without one bad call crashing the conversation.

**Technique.**

- **Schemas from type hints.** `genai_kit.tools.function_schema` reads the signature and the
  Google-style docstring: `str/int/float/bool`, `list[...]`, `Literal[...]`, `Enum`, `X | None`,
  defaults and per-argument descriptions become a JSON schema with `additionalProperties: false`.
- **Validation before execution.** Arguments are checked against the schema (unknown, missing,
  wrong type, not in enum) and gently coerced (`"3"` to `3`).
- **A guarded loop** (`tool_calling/agent.py`): model -> tool calls (possibly several in
  parallel) -> results appended as `tool` messages -> model again, until it answers.
  Tool exceptions and bad arguments become `ERROR: ...` text the model can read and correct.
  Identical repeated calls are refused, and a step limit bounds cost.
- **Safe tools.** The calculator walks the AST and allows only arithmetic, never `eval`.

## Run

```bash
python projects/04_tool_calling/demo.py
pytest projects/04_tool_calling
```

```
User: What's the weather in London, and convert 250 USD to EUR?
  tools: get_weather(ok), convert_currency(ok) | steps: 2
  Assistant: London is 12 C with light rain. 250 USD is about 231.48 EUR.

User: Calculate 19 * 23
  tools: calculate(error), calculate(ok) | steps: 3
  Assistant: 19 * 23 = 437.
```

The last case starts with a scripted wrong argument name (`expr` instead of `expression`); the
validation error goes back to the model, which retries with the right call.

## Notes

- Error text written *for the model* matters: "unknown argument(s): expr" fixes itself in one
  step, while a stack trace usually does not.
- Weather and exchange rates are fixed sample data, so the demo needs no network.
- The same registry is reused by the support assistant (06), the MCP server (07) and the
  approval workflow (09), where tools can be marked `sensitive=True`.
