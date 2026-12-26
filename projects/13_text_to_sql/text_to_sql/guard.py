"""Guardrails for model-written SQL. Two independent layers:

1. `SqlGuard.check` - static checks on the text before it runs (one SELECT/WITH statement,
   no comments, no write or admin keywords, only allow-listed tables, row limit).
2. `ReadOnlyDB` - the connection itself is read-only, an authorizer denies anything that is
   not a read of an allowed table, and a progress handler stops runaway queries.

Layer 1 gives clear error messages; layer 2 holds even if layer 1 has a gap.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path

from text_to_sql.db import schema_for_prompt


class UnsafeSQL(ValueError):
    """The query was rejected by a guardrail. The message says why."""


FORBIDDEN = {
    "insert", "update", "delete", "replace", "upsert", "merge", "drop", "alter", "create",
    "truncate", "attach", "detach", "pragma", "vacuum", "reindex", "analyze", "grant",
    "revoke", "begin", "commit", "rollback", "savepoint", "release", "load_extension",
}  # fmt: skip

_STRING = re.compile(r"'(?:[^']|'')*'")
_QUOTED_IDENT = re.compile(r'"((?:[^"]|"")*)"|`([^`]*)`|\[([^\]]*)\]')
_JOIN_REF = re.compile(r"\bjoin\s+([A-Za-z_][\w.]*)", re.I)
# FROM a, b AS x, c - everything up to the next clause keyword or closing bracket. Wrapped in a
# lookahead so matches do not consume text: FROM (SELECT ... FROM t) must also yield t.
_FROM_LIST = re.compile(
    r"(?=\bfrom\s+(.*?)(?=\b(?:where|group|order|limit|join|inner|left|right|full|cross|natural|"
    r"union|intersect|except|having|window|on)\b|\)|$))",
    re.I | re.S,
)
_CTE_NAME = re.compile(
    r"(?:\bwith(?:\s+recursive)?|,)\s*([A-Za-z_]\w*)\s*(?:\([^)]*\))?\s+as\s*\(", re.I
)
_WORD = re.compile(r"[A-Za-z_]\w*")


def _strip_literals(sql: str) -> str:
    """Blank out string literals and unquote identifiers so keyword checks see only code."""
    sql = _STRING.sub("''", sql)
    return _QUOTED_IDENT.sub(lambda m: next(g for g in m.groups() if g is not None), sql)


class SqlGuard:
    def __init__(self, allowed_tables: Iterable[str], max_rows: int = 200) -> None:
        self.allowed = {t.lower() for t in allowed_tables}
        self.max_rows = max_rows

    def check(self, sql: str) -> str:
        """Return a safe, row-limited version of `sql` or raise UnsafeSQL."""
        sql = sql.strip().rstrip(";").strip()
        if not sql:
            raise UnsafeSQL("empty query")
        code = _strip_literals(sql)
        if "--" in code or "/*" in code:
            raise UnsafeSQL("comments are not allowed")
        if ";" in code:
            raise UnsafeSQL("only one statement is allowed")
        first = code.split(None, 1)[0].lower()
        if first not in {"select", "with"}:
            raise UnsafeSQL(f"only SELECT queries are allowed, got {first.upper()}")
        words = {w.lower() for w in _WORD.findall(code)}
        if bad := sorted(words & FORBIDDEN):
            raise UnsafeSQL(f"forbidden keyword(s): {', '.join(bad).upper()}")

        ctes = {m.lower() for m in _CTE_NAME.findall(code)}
        tables = {t.lower() for t in _JOIN_REF.findall(code)}
        for group in _FROM_LIST.findall(code):
            for item in group.split(","):
                if (name := item.strip().split("(")[0].split()[:1]) and name[0] != "(":
                    tables.add(name[0].lower())
        if not tables and not ctes:
            raise UnsafeSQL("query must read from at least one allowed table")
        if denied := sorted(t for t in tables - ctes if t not in self.allowed):
            raise UnsafeSQL(
                f"table(s) not allowed: {', '.join(denied)}; "
                f"allowed: {', '.join(sorted(self.allowed))}"
            )
        # Always wrap, so a LIMIT inside the query can't exceed ours.
        return f"SELECT * FROM (\n{sql}\n) LIMIT {self.max_rows}"


class ReadOnlyDB:
    """Read-only connection that can only read allow-listed tables and stops slow queries."""

    def __init__(
        self, path: str | Path, allowed_tables: Iterable[str], *, timeout_s: float = 2.0
    ) -> None:
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        self.conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self.allowed = tuple(t.lower() for t in allowed_tables)
        self.timeout_s = timeout_s
        self._deadline = 0.0
        # Read the schema before the authorizer is installed (it blocks sqlite_master).
        self.schema = schema_for_prompt(self.conn, self.allowed)
        self.real_tables = {
            name.lower()
            for (name,) in self.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        self.conn.set_authorizer(self._authorize)
        self.conn.set_progress_handler(self._progress, 10_000)

    def _authorize(self, action: int, arg1, arg2, db_name, trigger) -> int:
        if action == sqlite3.SQLITE_READ:
            # arg1 is the table name. CTE reads are reported too, under the CTE name, so only
            # real tables (and the sqlite_ schema tables) are checked against the allow-list.
            table = (arg1 or "").lower()
            is_real = table in self.real_tables or table.startswith("sqlite_")
            ok = table in self.allowed or not is_real
            return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def _progress(self) -> int:
        return 1 if time.monotonic() > self._deadline else 0  # non-zero aborts the query

    def query(self, sql: str) -> tuple[list[str], list[tuple]]:
        self._deadline = time.monotonic() + self.timeout_s
        cursor = self.conn.execute(sql)
        columns = [d[0] for d in cursor.description or []]
        return columns, cursor.fetchall()

    def close(self) -> None:
        self.conn.close()
