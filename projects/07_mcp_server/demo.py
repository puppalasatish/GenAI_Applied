"""Demo: start the MCP server as a subprocess, talk to it, and let an LLM use its tools.

Run:  python projects/07_mcp_server/demo.py
"""

from __future__ import annotations

import json
import sys

from mcp_demo.client import MCPError, StdioMCPClient, mcp_tools_to_llm_schemas
from mcp_demo.mock_llm import notes_agent_brain

from genai_kit import LLMClient, Message, ScriptedProvider, get_provider


def ask_with_mcp_tools(mcp: StdioMCPClient, llm: LLMClient, question: str) -> str:
    """One question, answered by a model that can call the server's tools."""
    schemas = mcp_tools_to_llm_schemas(mcp.list_tools())
    messages = [Message.system("Use the notes tools to answer."), Message.user(question)]
    for _ in range(4):
        completion = llm.chat(messages, tools=schemas, label="mcp.agent")
        messages.append(completion.to_message())
        if not completion.tool_calls:
            return completion.text
        for call in completion.tool_calls:
            text, _is_error = mcp.call_tool(call.name, call.arguments)
            messages.append(Message.tool(call.id, call.name, text))
    return "Stopped after too many tool calls."


def sdk_comparison() -> None:
    """Point the same hand-written client at the official-SDK server: the protocol matches."""
    try:
        import mcp  # noqa: F401
    except ImportError:
        print("\n(official MCP SDK not installed; pip install -e '.[mcp]' to compare)")
        return
    with StdioMCPClient([sys.executable, "-m", "mcp_demo.sdk_server"]) as sdk:
        names = ", ".join(t["name"] for t in sdk.list_tools())
        text, _ = sdk.call_tool("count_words", {"text": "to be or not to be"})
        print(f"\nSame client, official-SDK server ({sdk.server_info['name']}): {names}")
        print("count_words ->", text)


def main() -> None:
    with StdioMCPClient() as mcp:
        print(f"Connected to {mcp.server_info['name']} {mcp.server_info['version']}")
        print("Tools:     ", ", ".join(t["name"] for t in mcp.list_tools()))
        print("Resources: ", ", ".join(r["uri"] for r in mcp.list_resources()))

        mcp.call_tool("add_note", {"title": "Refund rules", "body": "Annual plans: 14 days."})
        mcp.call_tool("add_note", {"title": "Standup", "body": "Demo the MCP server on Friday."})
        print("\nsearch_notes('refund') ->", mcp.call_tool("search_notes", {"query": "refund"})[0])
        print("count_words ->", mcp.call_tool("count_words", {"text": "to be or not to be"})[0])

        text, is_error = mcp.call_tool("count_words", {"txt": "typo in the argument name"})
        print(f"bad arguments -> isError={is_error}: {text}")
        try:
            mcp.call_tool("delete_everything", {})
        except MCPError as exc:
            print(f"unknown tool -> protocol error {exc}")

        security = mcp.read_resource("kb://security")
        print(f"\nkb://security starts with: {security.splitlines()[0]!r}")
        print("notes://all has", len(json.loads(mcp.read_resource("notes://all"))), "notes")

        llm = LLMClient(get_provider(ScriptedProvider(handler=notes_agent_brain)))
        question = "What did I note about refunds?"
        print(f"\nLLM + MCP tools\nUser: {question}")
        print(f"Assistant: {ask_with_mcp_tools(mcp, llm, question)}")

    sdk_comparison()


if __name__ == "__main__":
    main()
