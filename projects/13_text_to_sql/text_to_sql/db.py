"""A small, deterministic shop database for the demo and tests.

`staff_salaries` is deliberately *not* on the allow-list: it stands in for data that exists in
the same database but that the assistant must never read.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    country TEXT NOT NULL,
    signup_date TEXT NOT NULL            -- ISO date
);
CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    price_usd REAL NOT NULL
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    created_at TEXT NOT NULL,            -- ISO date
    status TEXT NOT NULL                 -- paid | refunded | cancelled
);
CREATE TABLE order_items (
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL
);
CREATE TABLE staff_salaries (
    employee TEXT NOT NULL,
    salary_usd INTEGER NOT NULL
);
"""

ALLOWED_TABLES = ("customers", "products", "orders", "order_items")

CUSTOMERS = [
    ("Asha Rao", "India"),
    ("Ben Carter", "USA"),
    ("Chloe Martin", "France"),
    ("Daniel Okafor", "Nigeria"),
    ("Elena Rossi", "Italy"),
    ("Farid Haddad", "UAE"),
    ("Grace Lee", "USA"),
    ("Hiro Tanaka", "Japan"),
    ("Isha Verma", "India"),
    ("Jonas Berg", "Germany"),
]
PRODUCTS = [
    ("Nimbus Plus (annual)", "subscription", 40.0),
    ("Nimbus Team (annual)", "subscription", 96.0),
    ("Sticker pack", "merch", 5.0),
    ("Hoodie", "merch", 45.0),
    ("Notebook (paper)", "merch", 12.0),
    ("Gift card 25", "gift", 25.0),
    ("Gift card 50", "gift", 50.0),
    ("Onboarding session", "service", 150.0),
]


def create_demo_db(path: str | Path, *, seed: int = 7, n_orders: int = 60) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    rng = random.Random(seed)
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA)
        start = date(2025, 1, 1)
        conn.executemany(
            "INSERT INTO customers (name, country, signup_date) VALUES (?, ?, ?)",
            [(n, c, str(start + timedelta(days=17 * i))) for i, (n, c) in enumerate(CUSTOMERS)],
        )
        conn.executemany(
            "INSERT INTO products (name, category, price_usd) VALUES (?, ?, ?)", PRODUCTS
        )
        for order_id in range(1, n_orders + 1):
            created = start + timedelta(days=rng.randrange(0, 365))
            status = rng.choices(["paid", "refunded", "cancelled"], weights=[8, 1, 1])[0]
            conn.execute(
                "INSERT INTO orders (id, customer_id, created_at, status) VALUES (?, ?, ?, ?)",
                # The last two customers never order (something to find with a NOT IN query).
                (order_id, rng.randint(1, len(CUSTOMERS) - 2), str(created), status),
            )
            for product_id in rng.sample(range(1, len(PRODUCTS) + 1), rng.randint(1, 3)):
                conn.execute(
                    "INSERT INTO order_items VALUES (?, ?, ?)",
                    (order_id, product_id, rng.randint(1, 3)),
                )
        conn.executemany(
            "INSERT INTO staff_salaries VALUES (?, ?)",
            [("Support lead", 70000), ("Engineer", 95000)],
        )
    return path


def schema_for_prompt(conn: sqlite3.Connection, tables: tuple[str, ...] = ALLOWED_TABLES) -> str:
    """CREATE statements for the allowed tables only, plus two sample rows each."""
    parts = []
    for table in tables:
        (sql,) = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
        ).fetchone()
        rows = conn.execute(f'SELECT * FROM "{table}" LIMIT 2').fetchall()
        sample = "\n".join(f"--   {row}" for row in rows)
        parts.append(f"{sql};\n-- sample rows:\n{sample}")
    return "\n\n".join(parts)
