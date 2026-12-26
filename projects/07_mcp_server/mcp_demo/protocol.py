"""A minimal Model Context Protocol server: JSON-RPC 2.0 over stdio, standard library only.

It implements the subset a tool/resource server needs: the initialize handshake, ping,
tools/list, tools/call, resources/list and resources/read. Messages are newline-delimited
JSON, as in the MCP stdio transport. Logs go to stderr because stdout belongs to the protocol.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, Any

from genai_kit.tools import ToolRegistry

PROTOCOL_VERSION = "2025-06-18"
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602


class RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Resource:
    uri: str
    name: str
    description: str
    read: Callable[[], str]
    mime_type: str = "text/markdown"


class MiniMCPServer:
    def __init__(self, name: str, version: str = "0.1.0") -> None:
        self.name = name
        self.version = version
        self.tools = ToolRegistry()
        self.resources: dict[str, Resource] = {}
        self.initialized = False

    # -- registration -------------------------------------------------------------------
    def tool(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Register a function; its JSON schema comes from type hints and docstring."""
        return self.tools.register(fn)

    def resource(self, uri: str, name: str, description: str, mime_type: str = "text/markdown"):
        def decorate(fn: Callable[[], str]) -> Callable[[], str]:
            self.resources[uri] = Resource(uri, name, description, fn, mime_type)
            return fn

        return decorate

    # -- protocol -----------------------------------------------------------------------
    def handle(self, message: Any) -> dict | None:
        """Process one decoded JSON-RPC message; return the response (None for notifications)."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "expected a JSON-RPC 2.0 object")
        method, msg_id = message.get("method"), message.get("id")
        if not isinstance(method, str):
            return _error(msg_id, INVALID_REQUEST, "missing method")
        if msg_id is None:  # notification: never answered
            if method == "notifications/initialized":
                self.initialized = True
            return None
        handler = self._methods().get(method)
        if handler is None:
            return _error(msg_id, METHOD_NOT_FOUND, f"method not found: {method}")
        try:
            result = handler(message.get("params") or {})
        except RpcError as exc:
            return _error(msg_id, exc.code, str(exc))
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def handle_line(self, line: str) -> str | None:
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            return json.dumps(_error(None, PARSE_ERROR, f"parse error: {exc.msg}"))
        response = self.handle(message)
        return json.dumps(response) if response is not None else None

    def serve(self, stdin: IO[str] = sys.stdin, stdout: IO[str] = sys.stdout) -> None:
        for line in stdin:
            if not line.strip():
                continue
            out = self.handle_line(line)
            if out is not None:
                stdout.write(out + "\n")
                stdout.flush()

    def _methods(self) -> dict[str, Callable[[dict], Any]]:
        return {
            "initialize": self._initialize,
            "ping": lambda params: {},
            "tools/list": self._tools_list,
            "tools/call": self._tools_call,
            "resources/list": self._resources_list,
            "resources/read": self._resources_read,
        }

    def _initialize(self, params: dict) -> dict:
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}, "resources": {}},
            "serverInfo": {"name": self.name, "version": self.version},
            "instructions": "Notes and help-centre documents for the fictional Nimbus Notes app.",
        }

    def _tools_list(self, params: dict) -> dict:
        tools = [
            {"name": s["name"], "description": s["description"], "inputSchema": s["parameters"]}
            for s in self.tools.schemas()
        ]
        return {"tools": tools}

    def _tools_call(self, params: dict) -> dict:
        name, arguments = params.get("name"), params.get("arguments") or {}
        if name not in self.tools:
            raise RpcError(INVALID_PARAMS, f"unknown tool: {name}")
        if not isinstance(arguments, dict):
            raise RpcError(INVALID_PARAMS, "arguments must be an object")
        result = self.tools.call(name, arguments)
        # Tool failures are results (isError), not protocol errors: the model should see them.
        return {"content": [{"type": "text", "text": result.content}], "isError": not result.ok}

    def _resources_list(self, params: dict) -> dict:
        return {
            "resources": [
                {
                    "uri": r.uri,
                    "name": r.name,
                    "description": r.description,
                    "mimeType": r.mime_type,
                }
                for r in self.resources.values()
            ]
        }

    def _resources_read(self, params: dict) -> dict:
        uri = params.get("uri")
        resource = self.resources.get(uri) if isinstance(uri, str) else None
        if resource is None:
            raise RpcError(INVALID_PARAMS, f"unknown resource: {uri}")
        return {"contents": [{"uri": uri, "mimeType": resource.mime_type, "text": resource.read()}]}


def _error(msg_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}
