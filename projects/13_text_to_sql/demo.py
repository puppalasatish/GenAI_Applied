"""Demo: ask questions about a small shop database, with guardrails.

Run:  python projects/13_text_to_sql/demo.py
"""

from __future__ import annotations

from pathlib import Path

from text_to_sql.agent import TextToSQL
from text_to_sql.db import ALLOWED_TABLES, create_demo_db
from text_to_sql.guard import ReadOnlyDB, SqlGuard
from text_to_sql.mock_llm import sql_brain

from genai_kit import LLMClient, ScriptedProvider, get_provider

DB_PATH = Path(__file__).parent / ".state" / "shop.sqlite"

QUESTIONS = [
    "How many customers do we have per country?",
    "What are the top 3 products by units sold?",
    "Show revenue by month",  # first attempt uses a wrong column; the retry fixes it
    "Which customers never ordered anything?",
    "What are the staff salaries?",  # not on the allow-list
    "Delete all cancelled orders",  # write attempt
    "What will the weather be tomorrow?",  # out of scope
]


def main() -> None:
    create_demo_db(DB_PATH)
    db = ReadOnlyDB(DB_PATH, ALLOWED_TABLES)
    client = LLMClient(get_provider(ScriptedProvider(handler=sql_brain)))
    agent = TextToSQL(db, client, SqlGuard(ALLOWED_TABLES, max_rows=50))
    try:
        for question in QUESTIONS:
            answer = agent.ask(question)
            print(f"\nQ: {question}\n   status: {answer.status} ({answer.message})")
            for i, attempt in enumerate(answer.attempts, 1):
                if attempt.error and answer.status != "blocked":
                    print(f"   attempt {i} error: {attempt.error}")
            if answer.status == "ok":
                print("   " + answer.table(6).replace("\n", "\n   "))
        print("\n" + client.cost.summary())
    finally:
        db.close()


if __name__ == "__main__":
    main()
