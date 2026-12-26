import sqlite3

import pytest
from text_to_sql.agent import TextToSQL, extract_sql
from text_to_sql.db import ALLOWED_TABLES, create_demo_db
from text_to_sql.guard import ReadOnlyDB, SqlGuard, UnsafeSQL
from text_to_sql.mock_llm import sql_brain

from genai_kit import LLMClient, ScriptedProvider


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    return create_demo_db(tmp_path_factory.mktemp("sql") / "shop.sqlite")


@pytest.fixture
def db(db_path):
    db = ReadOnlyDB(db_path, ALLOWED_TABLES)
    yield db
    db.close()


@pytest.fixture
def guard():
    return SqlGuard(ALLOWED_TABLES, max_rows=50)


def make_agent(db, guard, script=None):
    provider = ScriptedProvider(script=script, handler=sql_brain)
    return TextToSQL(db, LLMClient(provider), guard), provider


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM orders",
        "select count(*) from customers;",
        "WITH big AS (SELECT * FROM orders WHERE id > 5) SELECT COUNT(*) FROM big",
        "SELECT * FROM orders o, customers c WHERE o.customer_id = c.id",
        "SELECT name FROM customers WHERE name = 'Robert''); DROP TABLE orders; --'",
        'SELECT * FROM "orders"',
    ],
)
def test_guard_allows_safe_reads(guard, sql):
    safe = guard.check(sql)
    assert safe.startswith("SELECT * FROM (") and safe.endswith("LIMIT 50")


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        ("DELETE FROM orders", "only SELECT"),
        ("SELECT 1 FROM orders; DROP TABLE orders", "one statement"),
        ("SELECT * FROM orders -- sneaky", "comments"),
        ("SELECT * FROM orders /* x */", "comments"),
        ("SELECT * FROM staff_salaries", "not allowed"),
        ('SELECT * FROM "staff_salaries"', "not allowed"),
        ("SELECT * FROM orders, staff_salaries", "not allowed"),
        ("SELECT * FROM (SELECT * FROM staff_salaries)", "not allowed"),
        ("SELECT (SELECT max(salary_usd) FROM staff_salaries) FROM orders", "not allowed"),
        ("SELECT * FROM orders JOIN staff_salaries ON 1=1", "not allowed"),
        ("SELECT name FROM sqlite_master", "not allowed"),
        ("SELECT * FROM pragma_table_info('staff_salaries')", "not allowed"),
        ("WITH x AS (DELETE FROM orders) SELECT 1 FROM x", "forbidden"),
        ("SELECT 1", "at least one"),
        ("   ", "empty"),
    ],
)
def test_guard_blocks(guard, sql, reason):
    with pytest.raises(UnsafeSQL, match=reason):
        guard.check(sql)


def test_guard_limit_cannot_be_raised_from_inside(guard, db):
    _, rows = db.query(guard.check("SELECT * FROM order_items LIMIT 100000"))
    assert len(rows) == 50


def test_database_layer_blocks_even_without_the_guard(db):
    with pytest.raises(sqlite3.DatabaseError, match="prohibited|not authorized"):
        db.query("SELECT * FROM staff_salaries")
    with pytest.raises(sqlite3.DatabaseError):
        db.query("DELETE FROM orders")
    with pytest.raises(sqlite3.DatabaseError):
        db.query("SELECT name FROM sqlite_master")
    with pytest.raises(sqlite3.DatabaseError):
        db.query("ATTACH DATABASE ':memory:' AS other")


def test_database_layer_stops_runaway_queries(db_path):
    slow = ReadOnlyDB(db_path, ALLOWED_TABLES, timeout_s=0.2)
    runaway = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
        "SELECT COUNT(*) FROM c, orders"
    )
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        slow.query(runaway)
    slow.close()


def test_schema_prompt_hides_the_private_table(db):
    assert "CREATE TABLE orders" in db.schema
    assert "staff_salaries" not in db.schema


def test_extract_sql():
    assert extract_sql("Here:\n```sql\nSELECT 1\n```") == "SELECT 1"
    assert extract_sql("SELECT 2") == "SELECT 2"


def test_answers_a_question(db, guard):
    agent, _ = make_agent(db, guard)
    answer = agent.ask("How many customers do we have?")
    assert answer.status == "ok" and answer.rows == [(10,)]


def test_retry_fixes_sql_error(db, guard):
    agent, provider = make_agent(db, guard)
    answer = agent.ask("Show revenue by month")
    assert answer.status == "ok" and len(answer.attempts) == 2
    assert "no such column" in answer.attempts[0].error
    assert "o.created_at" in answer.sql
    assert len(provider.calls) == 2
    assert "The query failed" in provider.calls[1][-1].content


def test_blocked_requests_are_not_retried(db, guard):
    agent, provider = make_agent(db, guard)
    for question in ("Delete the cancelled orders", "List staff salaries"):
        answer = agent.ask(question)
        assert answer.status == "blocked"
    assert len(provider.calls) == 2


def test_refusal_and_give_up(db, guard):
    agent, _ = make_agent(db, guard)
    assert agent.ask("What is the weather?").status == "refused"
    broken = "```sql\nSELECT nope FROM orders\n```"
    agent, _ = make_agent(db, guard, script=[broken, broken, broken])
    answer = agent.ask("anything")
    assert answer.status == "failed" and len(answer.attempts) == 3


def test_table_rendering(db, guard):
    agent, _ = make_agent(db, guard)
    text = agent.ask("Which customers never ordered anything?").table()
    assert text.splitlines()[0].strip() == "name"
    assert "Isha Verma" in text and "Jonas Berg" in text
