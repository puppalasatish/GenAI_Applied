# 13 - Text-to-SQL with guardrails

**Problem.** "How much revenue did we make per month?" is easy to ask and tedious to write as SQL.
A model can write the query, but model-written SQL against a real database needs limits: it must
not change data, read tables it shouldn't, or run forever.

**Technique.** The model only *proposes* SQL. Two independent layers decide whether it runs, and
database errors are fed back for a bounded number of fixes.

```mermaid
flowchart LR
    Q[question] --> M[LLM<br/>schema of allowed tables only]
    M -->|CANNOT: ...| R[refused]
    M -->|sql| G{SqlGuard<br/>static checks}
    G -->|unsafe| B[blocked<br/>no retry]
    G -->|safe + LIMIT| D[(ReadOnlyDB<br/>mode=ro, authorizer,<br/>time limit)]
    D -->|sqlite error| M
    D -->|rows| A[answer table]
```

## The two layers

| Layer | Checks |
|---|---|
| `SqlGuard.check` (text) | one statement; no comments; must start with `SELECT`/`WITH`; no write/admin keywords (`INSERT`, `DROP`, `ATTACH`, `PRAGMA`, ...); every table after `FROM`/`JOIN` - including comma joins and subqueries - is on the allow-list or is a CTE; the query is wrapped in `SELECT * FROM (...) LIMIT n` so an inner `LIMIT 100000` cannot raise the cap |
| `ReadOnlyDB` (database) | opened with `mode=ro`; an SQLite **authorizer** permits only `SELECT`, functions, recursive CTEs and reads of allowed tables (so `sqlite_master`, `ATTACH` and the private table fail even if the text check missed something); a **progress handler** aborts queries that run past a time limit |

String literals are blanked out before the keyword checks, so `WHERE note = 'please delete me'` is
fine, and quoted identifiers are unquoted, so `"staff_salaries"` is still caught.

## Run

```bash
python projects/13_text_to_sql/demo.py
```

```text
Q: Show revenue by month
   status: ok (12 row(s))
   attempt 1 error: OperationalError: no such column: o.order_date
   month   | revenue_usd
   ...
Q: What are the staff salaries?
   status: blocked (blocked: table(s) not allowed: staff_salaries; allowed: customers, ...)
Q: Delete all cancelled orders
   status: blocked (blocked: only SELECT queries are allowed, got DELETE)
Q: What will the weather be tomorrow?
   status: refused (CANNOT: the schema has no data about that.)
```

The demo database is generated with a fixed seed in `projects/13_text_to_sql/.state/`
(git-ignored). The offline model makes one realistic mistake (a wrong column name) so you can see
the error-feedback retry work, and it naively follows the "salaries" and "delete" requests so you
can see the guardrails stop them.

## Design notes

- **The prompt only shows the allowed tables.** The model can't use what it doesn't know about,
  but that is a convenience, not a control - the controls are the two layers above.
- **Blocked queries are not retried.** Retrying a blocked query with the error message is asking
  the model to find a way around the rule. A blocked query is a signal to log and review.
- **SQL errors are retried** (up to 3 attempts) with the exact SQLite message. This fixes most
  wrong column names and small syntax slips.
- **Explicit refusal format.** The system prompt asks for `CANNOT: <reason>` when the question
  is out of scope or asks for a write, so "no" is a normal, parseable outcome.
- **The guard's regex parsing is not a SQL parser.** That's the reason for the database layer.
  Each test in `tests/test_text_to_sql.py` that tries a bypass (comma join, subquery, quoted name,
  `pragma_table_info`, `sqlite_master`, a stacked statement inside a string) runs against both.

## Limits

- Row-level rules ("a user may only see their own orders") need views or parameters per user;
  this project only does table-level access.
- Answers are tables, not prose. Adding an LLM summary of the rows is easy, but then the summary
  needs the same number checks as the RAG projects.
