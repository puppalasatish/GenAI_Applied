"""Command line: python -m code_explorer.cli <root> "<question>" [...]"""

from __future__ import annotations

import argparse

from code_explorer.ask import Explorer
from code_explorer.index import CodeIndex
from code_explorer.mock_llm import explorer_brain
from genai_kit import LLMClient, ScriptedProvider, get_provider


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask where things are in a Python codebase.")
    parser.add_argument("root", help="folder to index")
    parser.add_argument("questions", nargs="*", help='e.g. "where is LLMClient defined"')
    args = parser.parse_args(argv)

    index = CodeIndex.build(args.root)
    print("indexed:", index.stats())
    for rel, err in index.errors.items():
        print(f"  skipped {rel}: {err}")
    client = LLMClient(get_provider(ScriptedProvider(handler=explorer_brain(index.names()))))
    explorer = Explorer(index, client)
    for question in args.questions:
        answer = explorer.ask(question)
        print(f"\nQ: {question}  [{answer.route}: {', '.join(answer.tool_calls)}]")
        print(answer.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
