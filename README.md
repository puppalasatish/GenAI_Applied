# GenAI_Applied

Generative AI in practice: core concepts, hands-on projects, and the front end of AI systems
(prompting, agents, tool use and harness design).

This repository is my working notebook for applied generative AI, written as code rather than
notes. It has thirteen small projects and a shared toolkit. Each project takes one practical
problem, solves it with one main technique, and has tests and a short write-up of what worked
and what didn't.

Everything runs **offline by default**. Each project ships a deterministic scripted model that
follows the same contract as a real one, so you can run every demo and test without an API key.
Set one environment variable to switch to OpenAI, Azure OpenAI or a local Ollama model.

## Quickstart (offline, two commands)

```bash
pip install -e ".[dev]"
pytest && python scripts/run_all_demos.py
```

About 200 tests run in about 20 seconds, and all 13 demos pass with no network access. To try one
project with a real model, see [docs/configuration.md](docs/configuration.md):

```bash
pip install -e ".[openai]"
export GENAI_PROVIDER=ollama          # or openai / azure
python projects/05_rag/demo.py "Can I get my money back on a yearly plan?"
```

## Projects

| # | Problem | Main technique | Run |
|---|---|---|---|
| [01](projects/01_structured_output) | Get reliable JSON out of free text | Pydantic schemas, validate, then repair with the error message | `python projects/01_structured_output/demo.py` |
| [02](projects/02_document_extractor) | Pull fields and line items from invoices | Multimodal-ready extractor + arithmetic consistency checks | `python projects/02_document_extractor/demo.py` |
| [03](projects/03_prompt_patterns) | Build prompts that fit and generalise | Templates, similarity-selected few-shot, system prompts, token budgets | `python projects/03_prompt_patterns/demo.py` |
| [04](projects/04_tool_calling) | Let the model call functions safely | Schemas from type hints, argument validation, errors fed back, bounded loop | `python projects/04_tool_calling/demo.py` |
| [05](projects/05_rag) | Answer from documents, with citations | Chunking strategies, embedders and a vector store written from scratch, BM25, hybrid fusion, retrieval evals | `python projects/05_rag/demo.py` |
| [06](projects/06_support_assistant) | A support bot that answers, acts and escalates | Validated router + RAG + order tools + escalation rules | `python projects/06_support_assistant/demo.py` |
| [07](projects/07_mcp_server) | Expose tools to any MCP client | Model Context Protocol over stdio, built from scratch and with the official SDK | `python projects/07_mcp_server/demo.py` |
| [08](projects/08_multi_agent) | Split a task across specialised agents | Planner / workers / critic with a bounded revision loop; router-dispatcher | `python projects/08_multi_agent/demo.py` |
| [09](projects/09_human_in_the_loop) | Pause for a human before risky actions | Sensitive tools, approval policy, durable SQLite checkpoints, resume | `python projects/09_human_in_the_loop/demo.py` |
| [10](projects/10_evals) | Know whether a change made things worse | Golden set, cheap metrics, LLM judge, baseline comparison with exit codes | `python projects/10_evals/demo.py` |
| [11](projects/11_assistant_api) | Serve the assistant to other software | FastAPI, Server-Sent Events streaming, sessions, API key | `python projects/11_assistant_api/demo.py` |
| [12](projects/12_code_explorer) | "Where is X defined / used?" in a codebase | AST index; rules first, then the model with index queries as tools | `python projects/12_code_explorer/demo.py` |
| [13](projects/13_text_to_sql) | Ask questions of a database in plain English | Text-to-SQL with static checks and a read-only, authorizer-guarded connection | `python projects/13_text_to_sql/demo.py` |
| [tools](tools/transcribe) | Turn a folder of recordings into text | faster-whisper batch transcription, resumable, `.txt` + `.srt` | `python tools/transcribe/transcribe_folder.py videos/` |

## Architecture

```mermaid
flowchart TB
    subgraph projects["projects/01-13"]
        P1[structured output<br/>extraction]
        P2[prompting<br/>tool calling]
        P3[RAG<br/>support assistant]
        P4[agents<br/>human-in-the-loop]
        P5[evals<br/>API, MCP, SQL, code]
    end

    subgraph kit["genai_kit (shared)"]
        C[LLMClient<br/>retry + backoff, tracing, cost]
        S[structured<br/>validate + repair]
        T[tools<br/>schemas from type hints]
        R[retrieval<br/>tokenize, embed, vector store]
        G[grounding<br/>citations, IDK]
    end

    subgraph providers["providers (chosen by GENAI_PROVIDER)"]
        M[ScriptedProvider<br/>offline, deterministic]
        O[OpenAI]
        A[Azure OpenAI]
        L[Ollama]
    end

    projects --> kit
    S --> C
    C --> M
    C -.-> O
    C -.-> A
    C -.-> L
    D[(datasets/<br/>help-desk KB + golden QA)] --> R
```

- **`genai_kit/`** is small on purpose (about 1,300 lines). `LLMClient` wraps any provider with
  retries (exponential backoff with jitter, only on transient errors), a tracing span per call,
  and token and cost accounting. `generate_structured` handles schema prompts, parsing,
  validation and repair. `ToolRegistry` builds JSON schemas from type hints and docstrings and
  never lets a tool exception crash the loop. `retrieval` has a tokenizer, hashing and TF-IDF
  embedders, and a cosine vector store, all written from scratch with no dependencies.
- **`datasets/`** has a small knowledge base for a fictional notes app ("Nimbus Notes") and a
  14-question golden set. Several projects share them, so their results can be compared.
- **Each project** is a normal package (`projects/NN_name/<package>/`) with `demo.py`, `tests/`
  and a README covering the problem, the technique, the results and the limits.

## Design decisions

- **Offline first.** A scripted provider makes every demo and test deterministic and free, and
  it lets the tests exercise the hard paths (malformed JSON, tool errors, provider outages,
  regressions) on purpose. Real providers are one env var away and use the same code paths.
- **Build the core pieces myself before using a framework.** The vector store, BM25, the tool
  schema generator, the agent loops and a minimal MCP server are written by hand so I understand
  what the frameworks do. Where an official SDK matters for compatibility (MCP), the project
  uses it too and tests the two against each other.
- **Checks in code, not just in prompts.** Validation, citation checks, approval policies, SQL
  guardrails and loop limits are enforced by code that does not depend on the model behaving.
  [docs/harness-design.md](docs/harness-design.md) collects these patterns.
- **Measure before claiming.** Few-shot selection (03), retrieval (05) and the end-to-end
  assistant (10) have small evaluation sets. The READMEs report the numbers, including the ones
  that did not improve.
- **Small and readable.** Each project is a few hundred lines, so it can be read in one sitting.

## What I learned

- **Easy evaluation sets lie.** My first retrieval eval scored 1.0 for every configuration
  because the questions reused the documents' wording. Paraphrased questions separated the
  approaches (MRR from 0.60 to 0.95 across configurations). Hit-rate also hides whether the
  answer text is actually in the retrieved chunk, so I added an evidence metric.
- **Validation plus one repair turn fixes most structured-output failures.** Sending the exact
  Pydantic error back works better than simply asking again. Domain checks (do the line items
  add up?) catch what schemas cannot.
- **Tool errors are inputs, not exceptions.** Returning "ERROR: invalid arguments: ..." to the
  model lets it correct itself. Raising ends the conversation.
- **The harness matters more than the prompt wording.** Most of the reliability in these projects
  comes from what surrounds the model call: what goes into the context, how outputs are checked,
  when to stop, and what needs a human.
- **Averages hide regressions.** In the evals project a "faster" version lost only a few points on
  average, but the per-case comparison showed exactly which two questions broke and why.
- **LLM judges need checking too.** Tracking how often the judge agrees with simple checks showed
  cases where the judge was lenient. Those are the cases a person should read.
- **Durable state changes the design.** Human approvals arrive later, possibly in a different
  process. Designing the agent loop to be saved and resumed at any step was the biggest change in
  how I structure agents.

## Repository layout

```text
genai_kit/            shared toolkit (providers, client, structured, tools, retrieval, tracing)
datasets/             help-desk knowledge base and golden QA set
projects/NN_name/     13 projects, each with README, package, demo.py and tests/
tools/transcribe/     faster-whisper batch transcription utilities
docs/                 configuration and harness-design notes
scripts/              run_all_demos.py
tests/                tests for genai_kit
```

## Further reading

I keep a list of books and references on these topics at
[softbooktech.com/library](https://www.softbooktech.com/library/).

## License

MIT - see [LICENSE](LICENSE).
