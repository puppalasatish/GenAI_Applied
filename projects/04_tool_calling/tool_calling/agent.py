"""The tool loop: model proposes calls, code executes them, results go back to the model."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

from genai_kit import LLMClient, Message
from genai_kit.tools import ToolRegistry, ToolResult


@dataclass
class ToolLoopResult:
    answer: str
    messages: list[Message]
    steps: int
    stopped_reason: str  # "final" | "max_steps"
    tool_results: list[ToolResult] = field(default_factory=list)

    @property
    def tool_errors(self) -> list[ToolResult]:
        return [r for r in self.tool_results if not r.ok]


def run_tool_loop(
    client: LLMClient,
    registry: ToolRegistry,
    messages: list[Message],
    *,
    max_steps: int = 6,
    max_identical_calls: int = 2,
) -> ToolLoopResult:
    """Run until the model answers without tool calls, or the step limit is reached.

    Guard rails:
    * tool errors (unknown tool, bad arguments, exceptions) are returned to the model as
      text instead of crashing the loop, so it can correct itself;
    * an identical call (same name and arguments) repeated too often is refused;
    * a hard step limit bounds cost and latency.
    """
    with client.tracer.span("agent.run", max_steps=max_steps) as span:
        result = _loop(client, registry, messages, max_steps, max_identical_calls)
        span.set(steps=result.steps, stopped=result.stopped_reason)
        return result


def _loop(
    client: LLMClient,
    registry: ToolRegistry,
    messages: list[Message],
    max_steps: int,
    max_identical_calls: int,
) -> ToolLoopResult:
    convo = list(messages)
    results: list[ToolResult] = []
    seen: Counter[str] = Counter()
    for step in range(1, max_steps + 1):
        completion = client.chat(convo, tools=registry.schemas(), label=f"agent.step{step}")
        convo.append(completion.to_message())
        if not completion.tool_calls:
            return ToolLoopResult(completion.text, convo, step, "final", results)
        for call in completion.tool_calls:
            key = f"{call.name}:{json.dumps(call.arguments, sort_keys=True)}"
            seen[key] += 1
            with client.tracer.span(f"tool.{call.name}", arguments=call.arguments) as span:
                if seen[key] > max_identical_calls:
                    msg = "identical call repeated; use the earlier result or try something else"
                    result = ToolResult(call.name, False, f"ERROR: {msg}", msg)
                else:
                    result = registry.call(call.name, call.arguments)
                span.set(ok=result.ok)
            results.append(result)
            convo.append(Message.tool(call.id, call.name, result.content))
    answer = "I could not finish this request within the step limit."
    return ToolLoopResult(answer, convo, max_steps, "max_steps", results)
