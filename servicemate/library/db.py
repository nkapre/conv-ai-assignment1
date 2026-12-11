"""SQLite library database (owner: Dev C).

`reset()` rebuilds runtime/library.db from data/seed/library.json so that every
test case starts from the same known state; end-state checks in the test plan
are SQL queries against this file.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SEED = Path(__file__).resolve().parents[2] / "data" / "seed" / "library.json"

SCHEMA = """
CREATE TABLE customers (customer_id TEXT PRIMARY KEY, name TEXT, email TEXT, phone TEXT,
    status TEXT, outstanding_fine REAL, home_branch TEXT);
CREATE TABLE books (book_id TEXT PRIMARY KEY, title TEXT, author TEXT, genre TEXT, year INT,
    total_copies INT, available_copies INT CHECK (available_copies >= 0));
CREATE TABLE loans (loan_id TEXT PRIMARY KEY, customer_id TEXT REFERENCES customers,
    book_id TEXT REFERENCES books, borrowed_on TEXT, due_date TEXT, renewals INT, status TEXT);
CREATE TABLE reservations (reservation_id TEXT PRIMARY KEY, customer_id TEXT REFERENCES customers,
    book_id TEXT REFERENCES books, pickup_branch TEXT, created_on TEXT, status TEXT,
    hold_until TEXT, cancelled_on TEXT, fee_charged REAL DEFAULT 0, rule_versions TEXT);
CREATE TABLE idempotency (key TEXT PRIMARY KEY, customer_id TEXT, tool TEXT, args TEXT,
    result TEXT, created_on TEXT);
CREATE TABLE branches (name TEXT PRIMARY KEY);
"""


def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=5)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def reset(path: Path, seed: Path = SEED) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    data = json.loads(seed.read_text(encoding="utf-8"))
    conn = connect(path)
    with conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO branches VALUES (?)", [(b,) for b in data["branches"]])
        for table in ("customers", "books", "loans", "reservations"):
            for row in data[table]:
                cols = ", ".join(row)
                marks = ", ".join("?" for _ in row)
                conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(row.values()))
    conn.close()


def ensure(path: Path) -> None:
    if not Path(path).exists():
        reset(path)


def customer_names(path: Path) -> list[str]:
    conn = connect(path)
    try:
        return [r["name"] for r in conn.execute("SELECT name FROM customers")]
    finally:
        conn.close()


def next_id(conn: sqlite3.Connection, table: str, col: str, prefix: str) -> str:
    row = conn.execute(f"SELECT MAX(CAST(SUBSTR({col}, 2) AS INT)) AS m FROM {table}").fetchone()
    return f"{prefix}{(row['m'] or 0) + 1}"
