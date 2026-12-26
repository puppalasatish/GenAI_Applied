"""A small synchronous MCP client that talks to a server subprocess over stdio."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from mcp_demo.protocol import PROTOCOL_VERSION

PROJECT_DIR = Path(__file__).resolve().parents[1]


class MCPError(RuntimeError):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class StdioMCPClient:
    def __init__(self, command: list[str] | None = None, env: dict[str, str] | None = None):
        self.command = command or [sys.executable, "-m", "mcp_demo.server"]
        self.env = env
        self._ids = itertools.count(1)
        self.proc: subprocess.Popen[str] | None = None
        self.server_info: dict[str, Any] = {}

    def __enter__(self) -> StdioMCPClient:
        env = {**os.environ, **(self.env or {})}
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PROJECT_DIR), env.get("PYTHONPATH")]))
        self.proc = subprocess.Popen(
            self.command,
            cwd=PROJECT_DIR,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        init = self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "genai-applied-demo", "version": "0.1.0"},
            },
        )
        self.server_info = init.get("serverInfo", {})
        self.notify("notifications/initialized")
        return self

    def __exit__(self, *exc: object) -> None:
        if self.proc:
            assert self.proc.stdin is not None
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            if self.proc.stdout:
                self.proc.stdout.close()

    def _send(self, message: dict) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def notify(self, method: str, params: dict | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def request(self, method: str, params: dict | None = None) -> Any:
        msg_id = next(self._ids)
        self._send({"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}})
        assert self.proc and self.proc.stdout
        line = self.proc.stdout.readline()
        if not line:
            raise MCPError(-1, "server closed the connection")
        response = json.loads(line)
        if response.get("id") != msg_id:
            raise MCPError(-1, f"unexpected response id {response.get('id')}")
        if "error" in response:
            raise MCPError(response["error"]["code"], response["error"]["message"])
        return response["result"]

    # -- convenience --------------------------------------------------------------------
    def list_tools(self) -> list[dict]:
        return self.request("tools/list")["tools"]

    def call_tool(self, name: str, arguments: dict) -> tuple[str, bool]:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        text = "".join(c.get("text", "") for c in result["content"] if c["type"] == "text")
        return text, bool(result.get("isError"))

    def list_resources(self) -> list[dict]:
        return self.request("resources/list")["resources"]

    def read_resource(self, uri: str) -> str:
        return self.request("resources/read", {"uri": uri})["contents"][0]["text"]


def mcp_tools_to_llm_schemas(tools: list[dict]) -> list[dict]:
    """MCP tool descriptions -> the function schemas an LLM provider expects."""
    return [
        {"name": t["name"], "description": t.get("description", ""), "parameters": t["inputSchema"]}
        for t in tools
    ]
