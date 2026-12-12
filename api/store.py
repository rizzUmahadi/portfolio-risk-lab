"""Persistence in SQLite (standard library, one file): API keys, saved
portfolios with their owner, check history and an audit log.

SQLite is enough for one server. Moving to Postgres means re-implementing the
functions in this file; nothing else touches the database.

API keys are random 32-byte tokens shown once at creation. Only their SHA-256
hash is stored, so a leaked database does not leak usable keys.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    prefix TEXT NOT NULL,
    created_at TEXT NOT NULL,
    revoked_at TEXT
);
CREATE TABLE IF NOT EXISTS portfolios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner TEXT NOT NULL DEFAULT 'local',
    name TEXT NOT NULL,
    portfolio TEXT NOT NULL,
    limits TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (owner, name)
);
CREATE TABLE IF NOT EXISTS checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    portfolio_id INTEGER NOT NULL REFERENCES portfolios(id) ON DELETE CASCADE,
    checked_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',
    breaches INTEGER NOT NULL,
    result TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    owner TEXT,
    action TEXT NOT NULL,
    target TEXT,
    outcome TEXT NOT NULL,
    detail TEXT
);
"""


def _migrate(con: sqlite3.Connection) -> None:
    """Bring a v1.4 database up to date in place."""
    cols = {r[1] for r in con.execute("PRAGMA table_info(portfolios)")}
    if "owner" not in cols:
        # v1.4 had a global UNIQUE(name); rebuild the table with per-owner names
        con.executescript("""
            ALTER TABLE portfolios RENAME TO portfolios_v14;
            CREATE TABLE portfolios (
                id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT NOT NULL DEFAULT 'local',
                name TEXT NOT NULL, portfolio TEXT NOT NULL, limits TEXT NOT NULL,
                created_at TEXT NOT NULL, UNIQUE (owner, name));
            INSERT INTO portfolios (id, owner, name, portfolio, limits, created_at)
                SELECT id, 'local', name, portfolio, limits, created_at FROM portfolios_v14;
            DROP TABLE portfolios_v14;
        """)
    if "status" not in {r[1] for r in con.execute("PRAGMA table_info(checks)")}:
        con.execute("ALTER TABLE checks ADD COLUMN status TEXT NOT NULL DEFAULT 'ok'")


@contextmanager
def connect(path: str | None = None):
    con = sqlite3.connect(path or os.environ.get("RISKKIT_DB", "riskkit.db"))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    if con.execute("SELECT name FROM sqlite_master WHERE name = 'portfolios'").fetchone():
        _migrate(con)
    con.executescript(_SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


# ------------------------------------------------------------------ API keys

def create_api_key(owner: str, path: str | None = None) -> str:
    """Create a key for `owner` and return it. It cannot be shown again."""
    owner = owner.strip()
    if not owner:
        raise ValueError("Owner name is required.")
    key = "rk_" + secrets.token_urlsafe(32)
    with connect(path) as con:
        con.execute("INSERT INTO api_keys (owner, key_hash, prefix, created_at) VALUES (?, ?, ?, ?)",
                    (owner, _hash(key), key[:8], _now()))
    return key


def owner_for_key(key: str | None, path: str | None = None) -> str | None:
    if not key:
        return None
    h = _hash(key)
    with connect(path) as con:
        r = con.execute("SELECT owner, key_hash FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL",
                        (h,)).fetchone()
    return r["owner"] if r and hmac.compare_digest(r["key_hash"], h) else None


def revoke_api_keys(owner: str, path: str | None = None) -> int:
    with connect(path) as con:
        return con.execute("UPDATE api_keys SET revoked_at = ? WHERE owner = ? AND revoked_at IS NULL",
                           (_now(), owner)).rowcount


# ---------------------------------------------------------------- portfolios

def _row(r: sqlite3.Row) -> dict:
    return {"id": r["id"], "owner": r["owner"], "name": r["name"], "portfolio": json.loads(r["portfolio"]),
            "limits": json.loads(r["limits"]), "created_at": r["created_at"]}


def create(owner: str, name: str, portfolio: dict, limits: dict, path: str | None = None) -> dict:
    with connect(path) as con:
        try:
            cur = con.execute(
                "INSERT INTO portfolios (owner, name, portfolio, limits, created_at) VALUES (?, ?, ?, ?, ?)",
                (owner, name, json.dumps(portfolio), json.dumps(limits), _now()))
        except sqlite3.IntegrityError as e:
            raise ValueError(f"You already have a portfolio called {name!r}.") from e
        return _row(con.execute("SELECT * FROM portfolios WHERE id = ?", (cur.lastrowid,)).fetchone())


def list_all(owner: str | None = None, path: str | None = None) -> list[dict]:
    """owner=None lists every portfolio (the monitor job); otherwise only that owner's."""
    with connect(path) as con:
        if owner is None:
            rows = con.execute("SELECT * FROM portfolios ORDER BY id")
        else:
            rows = con.execute("SELECT * FROM portfolios WHERE owner = ? ORDER BY id", (owner,))
        return [_row(r) for r in rows]


def get(pid: int, owner: str, path: str | None = None) -> dict | None:
    """Returns None both when the portfolio doesn't exist and when it belongs to
    someone else, so callers can't probe for other users' ids."""
    with connect(path) as con:
        r = con.execute("SELECT * FROM portfolios WHERE id = ? AND owner = ?", (pid, owner)).fetchone()
        return _row(r) if r else None


def delete(pid: int, owner: str, path: str | None = None) -> bool:
    with connect(path) as con:
        return con.execute("DELETE FROM portfolios WHERE id = ? AND owner = ?", (pid, owner)).rowcount > 0


# -------------------------------------------------------------------- checks

def record_check(pid: int, result: dict, path: str | None = None) -> None:
    """Every attempt is recorded, including ones that failed to run (status 'error')."""
    with connect(path) as con:
        con.execute("INSERT INTO checks (portfolio_id, checked_at, status, breaches, result) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (pid, _now(), result.get("status", "error"), int(result.get("breaches", 0)),
                     json.dumps(result)))


def history(pid: int, limit: int = 50, path: str | None = None) -> list[dict]:
    with connect(path) as con:
        rows = con.execute("SELECT checked_at, result FROM checks WHERE portfolio_id = ? "
                           "ORDER BY id DESC LIMIT ?", (pid, limit))
        return [{"checked_at": r["checked_at"], **json.loads(r["result"])} for r in rows]


# --------------------------------------------------------------------- audit

def audit(action: str, outcome: str, owner: str | None = None, target: str | None = None,
          detail: str | None = None, path: str | None = None) -> None:
    with connect(path) as con:
        con.execute("INSERT INTO audit (at, owner, action, target, outcome, detail) VALUES (?, ?, ?, ?, ?, ?)",
                    (_now(), owner, action, target, outcome, detail))


def audit_log(owner: str | None = None, limit: int = 100, path: str | None = None) -> list[dict]:
    with connect(path) as con:
        q = "SELECT at, owner, action, target, outcome, detail FROM audit"
        args: tuple = ()
        if owner is not None:
            q += " WHERE owner = ?"
            args = (owner,)
        return [dict(r) for r in con.execute(q + " ORDER BY id DESC LIMIT ?", (*args, limit))]
