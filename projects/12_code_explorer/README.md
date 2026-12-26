# 12 - Codebase explorer: "where is X defined / used?"

**Problem.** Questions like "where is `LLMClient` defined?" or "who calls `generate_structured`?"
come up constantly when working in an unfamiliar codebase. Pasting files into a chat model is slow,
costs tokens, and the model may invent line numbers.

**Technique.** Build an exact index with Python's `ast` module, answer common question shapes
with rules, and give the model the same index queries as **tools** for everything else.

```mermaid
flowchart LR
    Q[question] --> P{regex rules<br/>match?}
    P -->|yes| T[index query]
    P -->|no| L[LLM with tools]
    L -->|find_definition / find_usages /<br/>find_callers / file_outline / search_code| T
    T --> A[answer with path:line]
    R[repo *.py] -->|ast.parse| I[(CodeIndex<br/>definitions + references)]
    I --> T
```

## What the index records

| Item | Details |
|---|---|
| Definitions | functions, async functions, methods, classes, module-level `UPPER_CASE` constants; qualified name (`genai_kit.client.LLMClient.chat`), signature from `ast.unparse`, first docstring line, start/end line |
| References | calls, loaded names, attribute access, imports, and type annotations; each with the enclosing scope, so "callers" is a simple group-by |
| Import aliases | `from shop.models import Cart as ShopCart` -> later `ShopCart()` counts as a use of `Cart` |
| Robustness | files that fail to parse are listed in `errors`, not fatal; `.venv`, `.git`, `build` etc. are skipped |

Nothing is imported or executed, so it is safe to point at code you don't trust.

## Run

```bash
python projects/12_code_explorer/demo.py        # indexes this whole repo (about 0.5 s)

cd projects/12_code_explorer
python -m code_explorer.cli ../.. "Who calls call_with_retry?" "What is in genai_kit/tools.py?"
```

Sample output:

```text
Q: Who calls generate_structured?  [rules: find_callers({'name': 'generate_structured'})]
projects.01_structured_output.structured_output.strategies.repair
projects.02_document_extractor.doc_extractor.extractor.InvoiceExtractor.extract
projects.06_support_assistant.support_assistant.router.LLMRouter.route
...

Q: Which code uses check_citations?  [llm: find_usages({'name': 'check_citations'})]
From the index (find_usages):
projects/05_rag/rag/pipeline.py:145 call in projects.05_rag.rag.pipeline.RagPipeline.answer
...
```

## Design notes

- **Rules first.** Six or seven question shapes cover most real use. They are answered with no
  model call, instantly and exactly. The model is only used when the question doesn't fit.
- **The model never sees raw files.** It gets tools that return short, capped text (15 lines),
  so the context stays small and every location it quotes comes from the index.
- **The tool loop is bounded** (`max_steps`); a model that keeps calling tools gets a clear
  "Stopped" answer instead of looping forever.
- **Name-based, not type-based.** `where_used("total")` finds every `.total()` call, whichever
  class it belongs to. Real type resolution needs a language server; for "where should I look"
  questions the name-based answer is usually enough, and it is honest about what it is.
- **Offline brain.** The scripted model picks out identifier-looking words (`snake_case`,
  `CamelCase`, dotted, or in backticks) and calls a lookup tool; without one it falls back to
  `search_code`. Plain English words like "handle" are not treated as identifiers.

## Limits

- Dynamic code (`getattr`, `importlib`, string dispatch) is invisible to a static index.
- Same-named functions in different modules are not told apart for `callers`.
- The fuzzy `search_code` uses five-letter prefixes; it finds `tokenize` from "tokenizer" but it
  is not semantic search. Embedding the docstrings (see project 05) would be the next step.
