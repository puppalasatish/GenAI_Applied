# 03 - Context engineering and prompt patterns

**Problem.** Most quality problems I hit in LLM features were context problems: the wrong
examples, untrusted text mixed with instructions, or a prompt that silently overflowed and lost
the important part.

**Techniques covered.**

| Pattern | Where | Idea |
|---|---|---|
| Strict templates | `templates.py` | `{{var}}` placeholders; missing *or unexpected* variables raise. Partials for reuse. |
| Sectioned system prompts | `system_prompt.py` | Role / Context / Rules / Output format / Examples, always in the same order, so diffs are readable. |
| Untrusted-input delimiting | `system_prompt.py` | `wrap_untrusted` puts user text in `<user_data>` tags and neutralises early closing tags; a cheap injection tripwire flags suspicious phrases for logging. |
| Dynamic few-shot | `few_shot.py` | Pick examples most similar to the input, but one per label first (diversity), under a token budget. |
| Token budgeting | `budget.py` | Fit prioritised sections into a window: keep, truncate the first that overflows, drop the rest; required sections must fit. Trim chat history oldest-first while protecting the system prompt and the last turns. |

## Run

```bash
python projects/03_prompt_patterns/demo.py
pytest projects/03_prompt_patterns
```

```
1) Few-shot: accuracy on the held-out set by number of examples
   k=0: 10%
   k=1: 80%
   k=5: 80%
4) Token budget for a RAG-style prompt (budget 140 tokens)
   used 139/140 tokens; kept [...]; truncated ['source_2']; dropped ['source_3']
```

The accuracy numbers come from the scripted brain (`mock_llm.py`), which reads the examples in
the prompt like a nearest-neighbour model and can only match label names without them. They show
*that the prompt carries the signal*, not how a real model scores. With `GENAI_PROVIDER=openai`
the same code measures a real model.

## Notes

- The example selector uses the lexical hashing embedder from `genai_kit`, so "two identical
  charges" pulls in "two-factor code" as a neighbour. A semantic embedding model fixes that;
  the diversity rule limits the damage either way.
- Delimiters and tripwires reduce prompt-injection risk; they do not remove it. Anything with
  side effects still needs tool-level permissions (see project 09).
- Token estimates use about 4 characters per token. Good enough for budgeting; use the provider's
  tokenizer when the margin matters.
