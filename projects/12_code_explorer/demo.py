"""Demo: index this repository (genai_kit and all projects) and ask about it.

Run:  python projects/12_code_explorer/demo.py
"""

from __future__ import annotations

from pathlib import Path

from code_explorer.cli import main as cli

REPO = Path(__file__).resolve().parents[2]

QUESTIONS = [
    "Where is LLMClient defined?",
    "What does call_with_retry do?",
    "Who calls generate_structured?",
    "Where is TransientLLMError used?",
    "What is in genai_kit/client.py?",
    # Not matched by the rules, so the model (offline: a scripted stand-in) picks a tool.
    "Which code uses check_citations?",
    "How does the tokenizer handle plurals?",
]

if __name__ == "__main__":
    cli([str(REPO), *QUESTIONS])
