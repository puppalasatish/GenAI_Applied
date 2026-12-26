"""Answer questions about a codebase.

Common question shapes are parsed with regular expressions and answered straight from the index
(fast, free, exact). Anything else goes to the model, which can call the same queries as tools.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from code_explorer.index import CodeIndex
from genai_kit import LLMClient, Message
from genai_kit.tools import ToolRegistry

SYSTEM = (
    "You answer questions about a Python codebase. Use the tools to look things up; never guess "
    "file names or line numbers. Quote locations as path:line. Keep answers short."
)
MAX_LINES = 15


class ExplorerTools:
    """Index queries formatted as compact text, used both by rules and as LLM tools."""

    def __init__(self, index: CodeIndex) -> None:
        self.index = index

    @staticmethod
    def _cap(lines: list[str], what: str) -> str:
        if not lines:
            return f"No {what} found."
        extra = len(lines) - MAX_LINES
        return "\n".join(lines[:MAX_LINES] + ([f"... and {extra} more"] if extra > 0 else []))

    def find_definition(self, name: str) -> str:
        """Find where a function, class, method or constant is defined.

        Args:
            name: Bare name like "chat" or dotted like "LLMClient.chat".
        """
        lines = []
        for d in self.index.where_defined(name):
            doc = f" - {d.doc}" if d.doc else ""
            sig = d.signature or d.name
            sig = sig if len(sig) <= 90 else sig[:87] + "..."
            lines.append(f"{d.location()} {d.kind} {d.qualname}: {sig}{doc}")
        return self._cap(lines, f"definition of {name!r}")

    def find_usages(self, name: str, kind: str = "") -> str:
        """Find where a name is used.

        Args:
            name: The name to look for.
            kind: Optional filter: call, name, attribute or import.
        """
        refs = self.index.where_used(name, (kind,) if kind else ())
        lines = [f"{r.location()} {r.kind} in {r.scope}" for r in refs]
        return self._cap(lines, f"usages of {name!r}")

    def find_callers(self, name: str) -> str:
        """List the functions and methods that call a given function.

        Args:
            name: Function or method name.
        """
        return self._cap(self.index.callers(name), f"callers of {name!r}")

    def file_outline(self, path: str) -> str:
        """Show the classes, functions and constants defined in one file.

        Args:
            path: File path relative to the indexed root, or just its tail like "client.py".
        """
        lines = []
        for d in self.index.outline(path):
            local = d.qualname.removeprefix(self.index.files[d.file] + ".")
            lines.append(f"{d.line:>4} {d.kind:<14} {local}")
        return self._cap(lines, f"definitions in {path!r}")

    def search_code(self, query: str) -> str:
        """Search definitions by words in their names and docstrings.

        Args:
            query: A few words describing what you are looking for.
        """
        lines = [
            f"{d.location()} {d.kind} {d.qualname}" + (f" - {d.doc}" if d.doc else "")
            for d in self.index.search(query)
        ]
        return self._cap(lines, f"definitions matching {query!r}")

    def registry(self) -> ToolRegistry:
        registry = ToolRegistry()
        tools = (
            self.find_definition,
            self.find_usages,
            self.find_callers,
            self.file_outline,
            self.search_code,
        )
        for fn in tools:
            registry.register(fn)
        return registry


_NAME = r"`?([A-Za-z_][\w.]*)`?"
_WHERE = rf"where (?:is|are) {_NAME}"
# (pattern, tool, extra arguments); the first match wins, so order matters.
_RULE_SPECS: list[tuple[str, str, dict]] = [
    (rf"{_WHERE} (?:defined|declared|implemented)", "find_definition", {}),
    (rf"what does {_NAME} do", "find_definition", {}),
    (rf"(?:who|what) calls {_NAME}", "find_callers", {}),
    (rf"callers of {_NAME}", "find_callers", {}),
    (rf"{_WHERE} called", "find_usages", {"kind": "call"}),
    (rf"{_WHERE} imported", "find_usages", {"kind": "import"}),
    (rf"{_WHERE} (?:used|referenced)", "find_usages", {}),
    (r"(?:outline of|what is in|what's in) `?([\w./-]+\.py)`?", "file_outline", {}),
]
RULES = [(re.compile(p, re.I), tool, extra) for p, tool, extra in _RULE_SPECS]


def parse_question(question: str) -> tuple[str, dict] | None:
    for pattern, tool, extra in RULES:
        match = pattern.search(question)
        if match:
            key = "path" if tool == "file_outline" else "name"
            return tool, {key: match.group(1).rstrip("."), **extra}
    return None


@dataclass
class Answer:
    text: str
    route: str  # "rules" | "llm"
    tool_calls: list[str] = field(default_factory=list)


class Explorer:
    def __init__(self, index: CodeIndex, client: LLMClient, max_steps: int = 4) -> None:
        self.tools = ExplorerTools(index)
        self.registry = self.tools.registry()
        self.client = client
        self.max_steps = max_steps

    def ask(self, question: str) -> Answer:
        parsed = parse_question(question)
        if parsed:
            tool, args = parsed
            result = self.registry.call(tool, args)
            return Answer(result.content, "rules", [f"{tool}({args})"])
        return self._ask_llm(question)

    def _ask_llm(self, question: str) -> Answer:
        messages = [Message.system(SYSTEM), Message.user(question)]
        calls: list[str] = []
        for _ in range(self.max_steps):
            completion = self.client.chat(messages, tools=self.registry.schemas(), label="explorer")
            messages.append(completion.to_message())
            if not completion.tool_calls:
                return Answer(completion.text, "llm", calls)
            for call in completion.tool_calls:
                result = self.registry.call(call.name, call.arguments)
                calls.append(f"{call.name}({call.arguments})")
                messages.append(Message.tool(call.id, call.name, result.content))
        return Answer("Stopped: too many tool calls without an answer.", "llm", calls)
