"""SQLite log of advisor sessions and every recommendation, with the outcome observed later.

This is the paper-trading record of PLAN.md Phase 6: nothing is ever sent to a broker.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, created TEXT, mode TEXT, session TEXT, ticker TEXT, settings TEXT
);
CREATE TABLE IF NOT EXISTS recommendations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT, created TEXT, mode TEXT, session TEXT, ticker TEXT, minute INTEGER, t INTEGER,
  price REAL, q INTEGER, budget_left REAL, action INTEGER, gain REAL, gain_lo REAL, gain_hi REAL,
  cost REAL, reason TEXT, state TEXT,
  close_price REAL, realized_gain REAL
);
CREATE INDEX IF NOT EXISTS rec_session ON recommendations(session_id);
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, password TEXT NOT NULL,
  admin INTEGER NOT NULL DEFAULT 0, disabled INTEGER NOT NULL DEFAULT 0, created REAL
);
CREATE TABLE IF NOT EXISTS invites (
  id INTEGER PRIMARY KEY AUTOINCREMENT, code_hash TEXT UNIQUE NOT NULL, admin INTEGER NOT NULL DEFAULT 0,
  created_by INTEGER, expires REAL, used_by INTEGER
);
CREATE TABLE IF NOT EXISTS logins (token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires REAL);
CREATE TABLE IF NOT EXISTS prefs (user_id INTEGER PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS holdings (
  user_id INTEGER NOT NULL, ticker TEXT NOT NULL, data TEXT NOT NULL, updated REAL, PRIMARY KEY (user_id, ticker)
);
"""


class DB:
    def __init__(self, file: Path | str) -> None:
        self.file = str(file)
        if self.file != ":memory:":
            Path(self.file).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.file, check_same_thread=False, timeout=15)
        if self.file != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)
            for table, col, kind in (("sessions", "user_id", "INTEGER NOT NULL DEFAULT 0"),
                                     ("sessions", "stopped", "INTEGER NOT NULL DEFAULT 0"),
                                     ("sessions", "state", "TEXT"), ("recommendations", "rec", "TEXT")):
                if col not in {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {kind}")
            self.conn.commit()

    def run(self, sql: str, args: tuple = ()) -> int:
        with self.lock, self.conn:
            return self.conn.execute(sql, args).rowcount

    def one(self, sql: str, args: tuple = ()) -> dict[str, Any] | None:
        with self.lock:
            r = self.conn.execute(sql, args).fetchone()
        return None if r is None else dict(r)

    def all(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def ping(self) -> None:
        with self.lock:
            self.conn.execute("SELECT 1 FROM sessions LIMIT 1").fetchone()

    def add_session(self, sid: str, created: str, mode: str, session: str, ticker: str, settings: dict,
                    user_id: int = 0) -> None:
        with self.lock, self.conn:
            self.conn.execute("INSERT INTO sessions (id, created, mode, session, ticker, settings, user_id) "
                              "VALUES (?,?,?,?,?,?,?)",
                              (sid, created, mode, session, ticker, json.dumps(settings), user_id))

    def save_state(self, sid: str, state: dict[str, Any]) -> None:
        """Holdings and budget of a running session, so that a restarted server can carry on with it."""
        self.run("UPDATE sessions SET state = ? WHERE id = ?", (json.dumps(state), sid))

    def stop_session(self, sid: str) -> None:
        self.run("UPDATE sessions SET stopped = 1 WHERE id = ?", (sid,))

    def resumable(self, session: str) -> list[dict[str, Any]]:
        """Live sessions of ``session`` that were not stopped, oldest first, with the advice they gave."""
        rows = self.all("SELECT * FROM sessions WHERE mode = 'live' AND session = ? AND stopped = 0 "
                        "AND state IS NOT NULL ORDER BY created", (session,))
        for r in rows:
            r["settings"], r["state"] = json.loads(r["settings"]), json.loads(r["state"])
            r["history"] = [json.loads(x["rec"]) for x in self.all(
                "SELECT rec FROM recommendations WHERE session_id = ? AND rec IS NOT NULL ORDER BY id", (r["id"],))]
        return rows

    def add_recommendation(self, row: dict[str, Any]) -> int:
        row = dict(row)
        row["state"] = json.dumps(row.get("state", {}))
        cols = ",".join(row)
        with self.lock, self.conn:
            cur = self.conn.execute(f"INSERT INTO recommendations ({cols}) VALUES ({','.join('?' * len(row))})",
                                    tuple(row.values()))
            return int(cur.lastrowid)

    def set_outcome(self, session_id: str, close_price: float) -> int:
        """Fill the close price and realized gain over HOLD (``u (S_close - S) - cost``) of a session's rows."""
        with self.lock, self.conn:
            cur = self.conn.execute(
                "UPDATE recommendations SET close_price = ?, realized_gain = action * (? - price) - cost "
                "WHERE session_id = ? AND close_price IS NULL", (close_price, close_price, session_id))
            return cur.rowcount

    def open_outcomes(self, before: str) -> list[dict]:
        """Live sessions before ``before`` whose advice has no outcome yet (the server was down at the close)."""
        with self.lock:
            rows = self.conn.execute("SELECT DISTINCT session_id, session, ticker FROM recommendations WHERE "
                                     "close_price IS NULL AND mode = 'live' AND session < ?", (before,)).fetchall()
        return [dict(r) for r in rows]

    def recommendations(self, session_id: str | None = None, limit: int = 500) -> list[dict]:
        q = "SELECT * FROM recommendations"
        args: tuple = ()
        if session_id:
            q += " WHERE session_id = ?"
            args = (session_id,)
        with self.lock:
            rows = self.conn.execute(q + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
        out = [dict(r) for r in rows]
        for r in out:
            r["state"] = json.loads(r["state"] or "{}")
            del r["rec"]  # the full record behind the page, only needed to resume a session
        return out

    def record(self) -> dict[str, Any]:
        """Paper-trading record: recommendations with an observed outcome, and trades among them."""
        with self.lock:
            r = self.conn.execute(
                "SELECT COUNT(*) n, SUM(action != 0) trades, AVG(CASE WHEN action != 0 THEN realized_gain END) "
                "mean_trade_gain, SUM(realized_gain) total_gain, AVG(CASE WHEN action != 0 THEN gain END) "
                "mean_expected_gain FROM recommendations WHERE close_price IS NOT NULL").fetchone()
        return dict(r)
