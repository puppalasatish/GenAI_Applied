# 11 - Assistant API with streaming (FastAPI + SSE)

**Problem.** A notebook demo is not something other software can call. To put the help-desk
assistant behind a web or chat front end it needs an HTTP API with input validation, sessions,
auth, error handling and token-by-token streaming.

**Technique.** A thin FastAPI layer over a plain Python `AssistantService` (retrieval + grounded
answer + history). Streaming uses Server-Sent Events.

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant S as AssistantService
    participant L as LLMClient
    C->>A: POST /v1/chat/stream {message, session_id}
    A->>S: stream(question, session)
    S->>S: retrieve sections, build grounded prompt + history
    S-->>C: event: meta {session_id, sources}
    loop tokens
        S->>L: stream()
        S-->>C: event: token {text}
    end
    S-->>C: event: done {answer, citations, grounded}
```

## Endpoints

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | always open, returns the model name |
| POST | `/v1/chat` | `{message, session_id?}` -> answer, citations, `grounded` flag |
| POST | `/v1/chat/stream` | same input; SSE events `meta`, `token`..., `done` (or `error`) |
| GET | `/v1/sessions/{id}` | conversation history, 404 if unknown |
| GET | `/v1/usage` | LLM calls, tokens, estimated cost since start |

## Run

```bash
pip install -e ".[api]"
python projects/11_assistant_api/demo.py                  # starts uvicorn on a free port, calls it

cd projects/11_assistant_api
uvicorn assistant_api.app:app --reload                    # then open http://127.0.0.1:8000/docs
curl -N -X POST localhost:8000/v1/chat/stream -H "Content-Type: application/json" \
     -d '{"message": "How often do notes sync?"}'
```

Set `ASSISTANT_API_KEY` to require an `X-API-Key` header on the `/v1` routes.

## Design notes

- **The service knows nothing about HTTP.** `AssistantService` returns dicts and yields
  `(event, data)` pairs; the app only validates, authenticates and serialises. Tests can cover
  either layer, and the same service could sit behind a queue worker instead.
- **Errors during a stream are sent in-band.** Once the first SSE byte is sent the status code is
  already 200, so a failure mid-generation becomes an `event: error`. Clients must handle it.
  The non-streaming route maps provider errors to `502` with a generic message, so upstream
  details (request ids, prompt fragments) do not leak.
- **No sources, no model call.** If retrieval finds nothing above the threshold the service
  answers "I don't know" directly. That is cheaper, and it removes the chance of an ungrounded
  answer.
- **`grounded` is computed, not trusted.** It is true only if the answer cites at least one source
  and every citation number points at a real source.
- **Strict input models.** Message length is capped and `session_id` is restricted to
  `[A-Za-z0-9_-]`; anything else is a `422` before it reaches the model.
- **Bounded memory.** Sessions live in an LRU-bounded in-memory store with a cap on turns, and only
  the last few turns go into the prompt. For more than one process this would move to Redis or a
  database.
- **API key compared in constant time** (`secrets.compare_digest`). Each response carries an
  `x-request-id` header that is also logged, to correlate client reports with traces.

## Tests

`tests/test_assistant_api.py` uses FastAPI's `TestClient`: health, citations, session history,
SSE event order (and that the streamed tokens equal the final answer), validation, API key, `502`
mapping without leaking details, in-band stream errors, the no-sources shortcut and the session
store bounds.
