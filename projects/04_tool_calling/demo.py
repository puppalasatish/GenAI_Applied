"""Demo: a tool-using assistant.

Run:  python projects/04_tool_calling/demo.py
"""

from __future__ import annotations

import json

from tool_calling.agent import run_tool_loop
from tool_calling.mock_llm import tool_brain
from tool_calling.tools import registry

from genai_kit import Completion, LLMClient, Message, ScriptedProvider, ToolCall, get_provider

SYSTEM = Message.system(
    "You are a helpful assistant. Use tools for facts and arithmetic; never guess numbers."
)

REQUESTS = [
    "What's the weather in London, and convert 250 USD to EUR?",
    "Calculate (12.5 * 4) / 3 + 2^3",
    "What's the weather in Atlantis?",
    "Calculate 19 * 23",  # first reply below uses a wrong argument name
]


def main() -> None:
    print("Schema generated from the get_weather type hints:")
    print(json.dumps(registry.get("get_weather").schema, indent=2))

    bad_call = Completion(tool_calls=[ToolCall("bad_0", "calculate", {"expr": "19 * 23"})])
    offline = ScriptedProvider(handler=tool_brain)
    client = LLMClient(get_provider(offline))

    for request in REQUESTS:
        if request.startswith("Calculate 19"):
            offline.script.append(bad_call)
        result = run_tool_loop(client, registry, [SYSTEM, Message.user(request)])
        calls = [f"{r.name}({'ok' if r.ok else 'error'})" for r in result.tool_results]
        print(f"\nUser: {request}")
        print(f"  tools: {', '.join(calls) or '-'} | steps: {result.steps}")
        print(f"  Assistant: {result.answer}")

    print("\nTrace:")
    print(client.tracer.render())
    print(f"\n{client.cost.summary()}")


if __name__ == "__main__":
    main()
