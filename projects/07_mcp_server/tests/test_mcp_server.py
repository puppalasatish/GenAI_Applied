from __future__ import annotations

import io
import json
import sys

import pytest
from mcp_demo.client import MCPError, StdioMCPClient, mcp_tools_to_llm_schemas
from mcp_demo.domain import NotesStore
from mcp_demo.protocol import INVALID_PARAMS, METHOD_NOT_FOUND, PARSE_ERROR, PROTOCOL_VERSION
from mcp_demo.server import build_server


def rpc(server, method, params=None, msg_id=1):
    return server.handle({"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}})


def test_initialize_and_notifications():
    server = build_server(NotesStore())
    result = rpc(server, "initialize", {"protocolVersion": PROTOCOL_VERSION})["result"]
    assert result["serverInfo"]["name"] == "nimbus-notes"
    assert "tools" in result["capabilities"]
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.initialized
    assert rpc(server, "ping")["result"] == {}


def test_tools_list_exposes_generated_schemas():
    tools = {t["name"]: t for t in rpc(build_server(NotesStore()), "tools/list")["result"]["tools"]}
    schema = tools["search_notes"]["inputSchema"]
    assert schema["required"] == ["query"]
    assert schema["properties"]["limit"] == {
        "type": "integer",
        "description": "Maximum number of notes to return.",
        "default": 5,
    }
    assert mcp_tools_to_llm_schemas(list(tools.values()))[0]["parameters"]["type"] == "object"


def test_tool_call_success_and_tool_level_errors():
    server = build_server(NotesStore())
    ok = rpc(server, "tools/call", {"name": "add_note", "arguments": {"title": "T", "body": "B"}})
    assert ok["result"]["isError"] is False
    assert json.loads(ok["result"]["content"][0]["text"]) == {"id": 1, "title": "T"}
    empty = rpc(server, "tools/call", {"name": "add_note", "arguments": {"title": " ", "body": ""}})
    assert empty["result"]["isError"] is True
    assert "title must not be empty" in empty["result"]["content"][0]["text"]


@pytest.mark.parametrize(
    ("message", "code"),
    [
        ({"jsonrpc": "2.0", "id": 1, "method": "nope"}, METHOD_NOT_FOUND),
        (
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "x"}},
            INVALID_PARAMS,
        ),
        (
            {"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"uri": "kb://x"}},
            INVALID_PARAMS,
        ),
    ],
)
def test_protocol_errors(message, code):
    assert build_server(NotesStore()).handle(message)["error"]["code"] == code


def test_parse_error_and_serve_loop():
    server = build_server(NotesStore())
    assert json.loads(server.handle_line("{not json"))["error"]["code"] == PARSE_ERROR
    stdin = io.StringIO(
        '{"jsonrpc":"2.0","id":1,"method":"ping"}\n\n'
        '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
        '{"jsonrpc":"2.0","id":2,"method":"resources/list"}\n'
    )
    stdout = io.StringIO()
    server.serve(stdin, stdout)
    replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2]
    uris = {r["uri"] for r in replies[1]["result"]["resources"]}
    assert {"notes://all", "kb://billing"} <= uris


def test_notes_persist_to_file(tmp_path):
    path = tmp_path / "notes.json"
    NotesStore(path).add("Groceries", "milk and eggs", ["home"])
    again = NotesStore(path)
    assert [n.title for n in again.search("eggs")] == ["Groceries"]


def test_stdio_subprocess_round_trip():
    with StdioMCPClient() as client:
        assert client.server_info["name"] == "nimbus-notes"
        client.call_tool("add_note", {"title": "Sync tip", "body": "Choose Sync now"})
        text, is_error = client.call_tool("search_notes", {"query": "sync"})
        assert not is_error and "Sync tip" in text
        assert client.read_resource("kb://billing").startswith("# Billing")
        with pytest.raises(MCPError):
            client.read_resource("kb://missing")


def test_same_client_works_against_official_sdk_server():
    pytest.importorskip("mcp")
    with StdioMCPClient([sys.executable, "-m", "mcp_demo.sdk_server"]) as client:
        assert {t["name"] for t in client.list_tools()} == {
            "add_note",
            "search_notes",
            "count_words",
        }
        text, is_error = client.call_tool("count_words", {"text": "a b a"})
        assert not is_error and json.loads(text)["unique_words"] == 2
        assert client.read_resource("kb://billing").startswith("# Billing")
