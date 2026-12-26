# Configuration

Everything runs offline by default. Environment variables switch on real model providers and a
few optional features. Nothing in the repository reads a `.env` file automatically; export the
variables in your shell or use your own tool (direnv, a VS Code launch config, etc.). Never
commit real keys; `.env` and `.env.*` are git-ignored.

## Provider selection

| Variable | Values | Default | Notes |
|---|---|---|---|
| `GENAI_PROVIDER` | `mock`, `openai`, `azure`, `ollama` | `mock` | `mock` uses each project's deterministic scripted model |

### OpenAI (`GENAI_PROVIDER=openai`)

| Variable | Required | Default |
|---|---|---|
| `OPENAI_API_KEY` | yes | - |
| `OPENAI_MODEL` | no | `gpt-4o-mini` |

### Azure OpenAI (`GENAI_PROVIDER=azure`)

| Variable | Required | Default |
|---|---|---|
| `AZURE_OPENAI_ENDPOINT` | yes | - |
| `AZURE_OPENAI_API_KEY` | yes | - |
| `AZURE_OPENAI_DEPLOYMENT` | yes | - |
| `AZURE_OPENAI_API_VERSION` | no | `2024-10-21` |

### Ollama (`GENAI_PROVIDER=ollama`)

Uses Ollama's OpenAI-compatible endpoint, so no key is needed.

| Variable | Required | Default |
|---|---|---|
| `OLLAMA_BASE_URL` | no | `http://localhost:11434/v1` |
| `OLLAMA_MODEL` | no | `llama3.1` |

The real providers need the `openai` package: `pip install -e ".[openai]"`.

## Other settings

| Variable | Used by | Purpose |
|---|---|---|
| `GENAI_LOG_LEVEL` | `genai_kit.tracing` | `DEBUG`, `INFO`, `WARNING` (default) |
| `ASSISTANT_API_KEY` | project 11 | if set, `/v1/*` routes require a matching `X-API-Key` header |
| `NOTES_FILE` | project 07 | JSON file where the MCP notes server persists notes (default: in memory) |

## Example

PowerShell:

```powershell
$env:GENAI_PROVIDER = "ollama"
$env:OLLAMA_MODEL = "llama3.1"
python projects/05_rag/demo.py
```

bash:

```bash
export GENAI_PROVIDER=openai
export OPENAI_API_KEY=...        # from your own secret store
python projects/01_structured_output/demo.py
```

## What changes with a real model

The code paths are the same; only the provider behind `LLMClient` changes. Expect:

- different wording, and occasionally different decisions (routes, tool calls, plans);
- validation retries in projects 01/02 actually being used;
- non-zero cost in the `CostTracker` summaries (prices are in `genai_kit/accounting.py`;
  update them for your model);
- the evals in project 10 becoming the way to tell whether the change was an improvement.

The tests always use the scripted provider, whatever `GENAI_PROVIDER` is set to.
