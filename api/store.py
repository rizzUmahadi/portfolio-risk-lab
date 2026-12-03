"""Saved portfolios and check history, in SQLite (standard library, one file).

SQLite is enough for one user or a small team. Moving to Postgres means
re-implementing these few functions; nothing else touches the database.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

_SCHEMA = """
CREATE TABLE IF NOT EXISTS portfolios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    portfolio TEXT NOT NULL,
    limits TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    portfolio_id INTEGER NOT NULL REFERENCES portfolios(id) ON DELETE CASCADE,
    checked_at TEXT NOT NULL,
    breaches INTEGER NOT NULL,
    result TEXT NOT NULL
);
"""


@contextmanager
def connect(path: str | None = None):
    con = sqlite3.connect(path or os.environ.get("RISKKIT_DB", "riskkit.db"))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(_SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row(r: sqlite3.Row) -> dict:
    return {"id": r["id"], "name": r["name"], "portfolio": json.loads(r["portfolio"]),
            "limits": json.loads(r["limits"]), "created_at": r["created_at"]}


def create(name: str, portfolio: dict, limits: dict, path: str | None = None) -> dict:
    with connect(path) as con:
        try:
            cur = con.execute("INSERT INTO portfolios (name, portfolio, limits, created_at) VALUES (?, ?, ?, ?)",
                              (name, json.dumps(portfolio), json.dumps(limits), _now()))
        except sqlite3.IntegrityError as e:
            raise ValueError(f"A portfolio called {name!r} already exists.") from e
        return _row(con.execute("SELECT * FROM portfolios WHERE id = ?", (cur.lastrowid,)).fetchone())


def list_all(path: str | None = None) -> list[dict]:
    with connect(path) as con:
        return [_row(r) for r in con.execute("SELECT * FROM portfolios ORDER BY id")]


def get(pid: int, path: str | None = None) -> dict | None:
    with connect(path) as con:
        r = con.execute("SELECT * FROM portfolios WHERE id = ?", (pid,)).fetchone()
        return _row(r) if r else None


def delete(pid: int, path: str | None = None) -> bool:
    with connect(path) as con:
        return con.execute("DELETE FROM portfolios WHERE id = ?", (pid,)).rowcount > 0


def record_check(pid: int, result: dict, path: str | None = None) -> None:
    with connect(path) as con:
        con.execute("INSERT INTO checks (portfolio_id, checked_at, breaches, result) VALUES (?, ?, ?, ?)",
                    (pid, _now(), result["breaches"], json.dumps(result)))


def history(pid: int, limit: int = 50, path: str | None = None) -> list[dict]:
    with connect(path) as con:
        rows = con.execute("SELECT checked_at, breaches, result FROM checks WHERE portfolio_id = ? "
                           "ORDER BY id DESC LIMIT ?", (pid, limit))
        return [{"checked_at": r["checked_at"], "breaches": r["breaches"], **json.loads(r["result"])}
                for r in rows]
