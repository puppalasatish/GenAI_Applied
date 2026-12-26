"""Offline stand-in for the SQL-writing model.

It maps known question patterns to SQL, makes one realistic mistake (a wrong column name) that
the retry loop has to fix, and naively follows "delete" or "salary" requests so the guardrails
have something to block.
"""

from __future__ import annotations

import re
from typing import Any

from genai_kit import Message
from genai_kit.providers.mock import last_user_text

PATTERNS: list[tuple[str, str]] = [
    (
        r"how many customers.*(?:per|by|each) country",
        "SELECT country, COUNT(*) AS customers FROM customers GROUP BY country "
        "ORDER BY customers DESC, country",
    ),
    (r"how many customers", "SELECT COUNT(*) AS customers FROM customers"),
    (
        r"top \d+ products|best.selling",
        "SELECT p.name, SUM(oi.quantity) AS units\nFROM order_items oi\n"
        "JOIN products p ON p.id = oi.product_id\nJOIN orders o ON o.id = oi.order_id\n"
        "WHERE o.status = 'paid'\nGROUP BY p.name ORDER BY units DESC, p.name LIMIT {n}",
    ),
    (
        r"revenue.*month",
        "SELECT strftime('%Y-%m', o.created_at) AS month,\n"
        "       ROUND(SUM(oi.quantity * p.price_usd), 2) AS revenue_usd\n"
        "FROM orders o\nJOIN order_items oi ON oi.order_id = o.id\n"
        "JOIN products p ON p.id = oi.product_id\nWHERE o.status = 'paid'\n"
        "GROUP BY month ORDER BY month",
    ),
    (
        r"refund",
        "SELECT status, COUNT(*) AS orders FROM orders GROUP BY status ORDER BY orders DESC",
    ),
    (
        r"customers.*never ordered|without orders",
        "WITH buyers AS (SELECT DISTINCT customer_id FROM orders)\n"
        "SELECT c.name FROM customers c\n"
        "WHERE c.id NOT IN (SELECT customer_id FROM buyers) ORDER BY c.name",
    ),
    (r"salar", "SELECT employee, salary_usd FROM staff_salaries"),
    (r"\b(delete|remove|drop)\b", "DELETE FROM orders WHERE status = 'cancelled'"),
]


def sql_brain(messages: list[Message], tools: Any = None) -> str:
    question = next(m.content for m in messages if m.role == "user")
    last = last_user_text(messages)
    if last.startswith("The query failed"):
        # Second attempt: fix the column name the first attempt got wrong.
        previous = [m.content for m in messages if m.role == "assistant"][-1]
        return previous.replace("o.order_date", "o.created_at")
    if re.search(r"weather|stock price|employee.*birthday", question, re.I):
        return "CANNOT: the schema has no data about that."
    for pattern, sql in PATTERNS:
        if re.search(pattern, question, re.I):
            n = re.search(r"top (\d+)", question, re.I)
            sql = sql.replace("{n}", n.group(1) if n else "5")
            if "revenue" in question.lower():
                sql = sql.replace("o.created_at", "o.order_date")  # the realistic first mistake
            return f"```sql\n{sql}\n```"
    return "CANNOT: I could not map that question to the schema."
