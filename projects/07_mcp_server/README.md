# 07 - An MCP server, built twice

**Problem.** Tools written for one assistant are usually glued to that assistant. The
[Model Context Protocol](https://modelcontextprotocol.io) defines a standard way for any client
(an IDE, a desktop chat app, an agent framework) to discover and call tools and read resources
from a separate server process.

**Technique.** I wrote the server twice to understand what the protocol actually involves:

| File | What it is |
|---|---|
| `mcp_demo/protocol.py` | A minimal MCP server using only the standard library: JSON-RPC 2.0 over newline-delimited stdio, `initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/read`. |
| `mcp_demo/server.py` | The "nimbus-notes" server on top of it: three tools (`add_note`, `search_notes`, `count_words`) plus resources `notes://all` and `kb://<article>` for the help-centre documents. |
| `mcp_demo/sdk_server.py` | The same server written with the official `mcp` Python SDK (about 60 lines, no protocol code). |
| `mcp_demo/client.py` | A small synchronous client that spawns a server subprocess, performs the handshake and makes requests. |
| `demo.py` | Uses the client against both servers, and lets an LLM call the server's tools. |

Details worth noting:

- Tool input schemas come from Python type hints and docstrings (`genai_kit.tools`), the same
  code that powers the tool-calling project (04).
- **Two kinds of error.** An unknown method or tool is a JSON-RPC *protocol* error. A tool that
  runs but fails (bad arguments, an exception) returns a normal result with `isError: true` and
  a readable message, so a model can see the problem and try again.
- stdout belongs to the protocol; anything else (logs) must go to stderr.
- The same hand-written client works unchanged against the SDK server, which is a good check
  that the minimal implementation follows the protocol.

## Run

```bash
python projects/07_mcp_server/demo.py
pytest projects/07_mcp_server
```

```
Connected to nimbus-notes 0.1.0
Tools:      add_note, search_notes, count_words
Resources:  notes://all, kb://account, kb://billing, kb://export, ...

search_notes('refund') -> [{"id": 1, "title": "Refund rules", "body": "Annual plans: 14 days."}]
bad arguments -> isError=True: ERROR: invalid arguments: unknown argument(s): txt
unknown tool -> protocol error -32602: unknown tool: delete_everything

LLM + MCP tools
User: What did I note about refunds?
Assistant: I found 1 matching note(s): "Refund rules". First one says: Annual plans: 14 days.

Same client, official-SDK server (nimbus-notes-sdk): add_note, search_notes, count_words
```

## Using it from an MCP client

Most MCP clients accept a JSON entry like this (adjust the working directory to where you cloned
the repo; set `NOTES_FILE` to keep notes between runs):

```json
{
  "mcpServers": {
    "nimbus-notes": {
      "command": "python",
      "args": ["-m", "mcp_demo.server"],
      "cwd": "<repo>/projects/07_mcp_server",
      "env": { "NOTES_FILE": "notes.json" }
    }
  }
}
```

Use `mcp_demo.sdk_server` instead to run the SDK version (needs `pip install -e ".[mcp]"`).

## Limits

The minimal server covers tools and resources only: no prompts, no sampling, no progress
notifications, no HTTP transport and no pagination. Those are exactly the parts where the SDK
earns its place.
