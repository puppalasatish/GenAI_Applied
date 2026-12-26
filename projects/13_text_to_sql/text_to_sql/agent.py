"""Question -> SQL -> guardrails -> execute, with error feedback and a bounded retry."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field

from genai_kit import LLMClient, Message
from text_to_sql.guard import ReadOnlyDB, SqlGuard, UnsafeSQL

SYSTEM = """You translate questions into one SQLite SELECT query.
Rules:
- Use only the tables and columns in the schema below. Other tables are off limits.
- Read-only: never write INSERT, UPDATE, DELETE or DDL. If asked to change data, reply
  exactly: CANNOT: read-only access.
- If the question cannot be answered from the schema, reply exactly: CANNOT: <short reason>.
- Dates are ISO strings (YYYY-MM-DD); use strftime or substr on them.
- Return the query in a ```sql code block and nothing else.

Schema:
{schema}"""

_SQL_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str:
    match = _SQL_BLOCK.search(text)
    return (match.group(1) if match else text).strip()


@dataclass
class Attempt:
    sql: str
    error: str = ""


@dataclass
class SqlAnswer:
    question: str
    status: str  # ok | refused | blocked | failed
    sql: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    message: str = ""
    attempts: list[Attempt] = field(default_factory=list)

    def table(self, max_rows: int = 10) -> str:
        if not self.columns:
            return self.message
        widths = [
            max(len(str(v)) for v in [c, *(r[i] for r in self.rows[:max_rows])])
            for i, c in enumerate(self.columns)
        ]
        line = lambda vals: " | ".join(str(v).ljust(w) for v, w in zip(vals, widths, strict=True))  # noqa: E731
        out = [line(self.columns), "-+-".join("-" * w for w in widths)]
        out += [line(r) for r in self.rows[:max_rows]]
        if len(self.rows) > max_rows:
            out.append(f"... {len(self.rows) - max_rows} more rows")
        return "\n".join(out)


class TextToSQL:
    def __init__(
        self, db: ReadOnlyDB, client: LLMClient, guard: SqlGuard, max_attempts: int = 3
    ) -> None:
        self.db = db
        self.client = client
        self.guard = guard
        self.max_attempts = max_attempts
        self.system = SYSTEM.format(schema=db.schema)

    def ask(self, question: str) -> SqlAnswer:
        messages = [Message.system(self.system), Message.user(question)]
        answer = SqlAnswer(question, "failed")
        for _ in range(self.max_attempts):
            reply = self.client.chat(messages, label="text_to_sql").text
            if reply.strip().upper().startswith("CANNOT"):
                answer.status, answer.message = "refused", reply.strip()
                return answer
            sql = extract_sql(reply)
            attempt = Attempt(sql)
            answer.attempts.append(attempt)
            try:
                safe_sql = self.guard.check(sql)
            except UnsafeSQL as exc:
                # Not retried: a model that tried to write or read a forbidden table should be
                # looked at, not nudged until it finds a way around the rule.
                attempt.error = f"blocked: {exc}"
                answer.status, answer.sql, answer.message = "blocked", sql, attempt.error
                return answer
            try:
                answer.columns, answer.rows = self.db.query(safe_sql)
            except sqlite3.Error as exc:
                attempt.error = f"{type(exc).__name__}: {exc}"
                messages += [
                    Message.assistant(reply),
                    Message.user(
                        f"The query failed with: {attempt.error}\n"
                        "Fix it and return only the corrected query."
                    ),
                ]
                continue
            answer.status, answer.sql = "ok", sql
            answer.message = f"{len(answer.rows)} row(s)"
            return answer
        answer.message = f"gave up after {self.max_attempts} attempts: {answer.attempts[-1].error}"
        return answer
