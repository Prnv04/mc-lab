"""Invite-only accounts (Phase 9): invite code plus password, cookie sessions, rate limits.

Off by default, for use on one's own computer, where the app only listens on localhost.
``MCLAB_AUTH=on`` (always set in the hosted setup) requires a login on every route except
the health check and the login itself.

* Passwords: scrypt with a random salt per user; only the hash is stored.
* Sessions: a random token in an HttpOnly, SameSite=Lax cookie; only its SHA-256 is stored.
* Invite codes: single use, expire after 7 days, stored hashed.
* State-changing requests and websockets must come from the app's own origin.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from mclab.api.db import DB

COOKIE = "mclab_session"
SESSION_DAYS = 30
INVITE_DAYS = 7
USERNAME = re.compile(r"[a-z0-9][a-z0-9_.-]{2,31}")
MIN_PASSWORD, MAX_PASSWORD = 10, 200
N, R, P = 2**15, 8, 1  # scrypt cost: about 32 MB and 0.1 s per check


class AuthError(ValueError):
    """A problem the user can fix; the message is shown to them."""


@dataclass(frozen=True)
class User:
    id: int
    name: str
    admin: bool


LOCAL = User(0, "local", True)  # the only user when accounts are off


def enabled() -> bool:
    return os.environ.get("MCLAB_AUTH", "off").lower() in ("on", "1", "true")


def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=N, r=R, p=P, maxmem=2**27)
    return f"scrypt${N}${R}${P}${salt.hex()}${h.hex()}"


def check_password(pw: str, stored: str) -> bool:
    _, n, r, p, salt, h = stored.split("$")
    got = hashlib.scrypt(pw.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), maxmem=2**27)
    return hmac.compare_digest(got.hex(), h)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Accounts:
    def __init__(self, db: DB) -> None:
        self.db = db
        self._dummy = hash_password(secrets.token_hex(8))  # checked for unknown names, so timing does not reveal them
        self._scrypt = threading.BoundedSemaphore(2)  # at most 64 MB of password hashing at a time

    # ---------------------------------------------------------------- invites and users
    def invite(self, admin: bool = False, created_by: int | None = None) -> str:
        code = "-".join(secrets.token_hex(2) for _ in range(4))  # 64 random bits, easy to read out
        self.db.run("INSERT INTO invites (code_hash, admin, created_by, expires) VALUES (?,?,?,?)",
                    (_digest(code), int(admin), created_by, time.time() + INVITE_DAYS * 86400))
        return code

    @staticmethod
    def _valid(name: str, pw: str) -> str:
        name = name.strip().lower()
        if not USERNAME.fullmatch(name):
            raise AuthError("Use 3 to 32 letters, digits, dots, dashes or underscores for the username.")
        if not MIN_PASSWORD <= len(pw) <= MAX_PASSWORD:
            raise AuthError(f"Use a password of {MIN_PASSWORD} to {MAX_PASSWORD} characters.")
        if name in pw.lower():
            raise AuthError("The password must not contain the username.")
        return name

    def signup(self, code: str, name: str, pw: str) -> User:
        name = self._valid(name, pw)
        with self._scrypt:
            h = hash_password(pw)
        with self.db.lock, self.db.conn as c:  # one transaction: a code can never be used twice
            inv = c.execute("SELECT id, admin FROM invites WHERE code_hash = ? AND used_by IS NULL AND expires > ?",
                            (_digest(code.strip().lower()), time.time())).fetchone()
            if inv is None:
                raise AuthError("That invite code is not valid. It may have been used or have expired.")
            if c.execute("SELECT 1 FROM users WHERE name = ?", (name,)).fetchone():
                raise AuthError("That username is taken.")
            uid = int(c.execute("INSERT INTO users (name, password, admin, created) VALUES (?,?,?,?)",
                                (name, h, inv["admin"], time.time())).lastrowid)
            c.execute("UPDATE invites SET used_by = ? WHERE id = ?", (uid, inv["id"]))
        return User(uid, name, bool(inv["admin"]))

    def login(self, name: str, pw: str) -> User:
        row = self.db.one("SELECT * FROM users WHERE name = ?", (name.strip().lower(),))
        with self._scrypt:
            ok = check_password(pw[:MAX_PASSWORD], row["password"] if row else self._dummy)
        if not row or not ok or row["disabled"]:
            raise AuthError("Wrong username or password.")
        return User(row["id"], row["name"], bool(row["admin"]))

    def set_password(self, uid: int, pw: str) -> None:
        row = self.db.one("SELECT name FROM users WHERE id = ?", (uid,))
        if row is None:
            raise AuthError("No such user.")
        self._valid(row["name"], pw)
        self.db.run("UPDATE users SET password = ? WHERE id = ?", (hash_password(pw), uid))
        self.db.run("DELETE FROM logins WHERE user_id = ?", (uid,))  # signs out every device

    def set_disabled(self, uid: int, disabled: bool) -> None:
        self.db.run("UPDATE users SET disabled = ? WHERE id = ?", (int(disabled), uid))
        if disabled:
            self.db.run("DELETE FROM logins WHERE user_id = ?", (uid,))

    def users(self) -> list[dict[str, Any]]:
        return self.db.all("SELECT id, name, admin, disabled, created FROM users ORDER BY id")

    # ---------------------------------------------------------------- login sessions
    def open_login(self, user: User) -> str:
        token = secrets.token_urlsafe(32)
        self.db.run("DELETE FROM logins WHERE expires < ?", (time.time(),))
        self.db.run("INSERT INTO logins VALUES (?,?,?)", (_digest(token), user.id, time.time() + SESSION_DAYS * 86400))
        return token

    def user_for(self, token: str | None) -> User | None:
        if not token:
            return None
        r = self.db.one("SELECT u.id, u.name, u.admin FROM logins l JOIN users u ON u.id = l.user_id "
                        "WHERE l.token_hash = ? AND l.expires > ? AND u.disabled = 0", (_digest(token), time.time()))
        return None if r is None else User(r["id"], r["name"], bool(r["admin"]))

    def close_login(self, token: str | None) -> None:
        if token:
            self.db.run("DELETE FROM logins WHERE token_hash = ?", (_digest(token),))


class RateLimit:
    """Sliding windows kept in memory (the API is one process)."""

    def __init__(self) -> None:
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, kind: str, who: str, limit: int, per_s: float) -> float:
        """Count one request. Returns 0 when allowed, else the seconds to wait."""
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > 20_000:  # forget idle clients
                for k in [k for k, q in self._hits.items() if not q or now - q[-1] > 3600]:
                    del self._hits[k]
            q = self._hits[(kind, who)]
            while q and now - q[0] >= per_s:
                q.popleft()
            if len(q) >= limit:
                return per_s - (now - q[0])
            q.append(now)
            return 0.0


# (method, path prefix) -> name, requests, seconds. The first match also counts towards "all".
LIMITS = [
    ("POST", "/auth/login", "login", 10, 300.0),
    ("POST", "/auth/signup", "signup", 10, 3600.0),
    ("POST", "/auth/password", "login", 10, 300.0),
    ("POST", "/lab/run", "lab", 12, 60.0),
    ("POST", "/advisor/session", "advisor", 12, 60.0),
    ("POST", "/universe/", "prepare", 10, 3600.0),
    ("GET", "/options/", "options", 30, 60.0),
    ("GET", "/forecast/", "forecast", 120, 60.0),
]
ALL_LIMIT = (600, 60.0)


def limit_for(method: str, path: str) -> tuple[str, int, float] | None:
    for m, prefix, name, n, per in LIMITS:
        if method == m and path.startswith(prefix):
            return name, n, per
    return None


def main(argv: list[str] | None = None) -> None:
    """``python -m mclab.api.auth invite [--admin] | users | disable NAME | enable NAME | reset NAME``"""
    import argparse
    import getpass

    from mclab.workers.refresh import db_file

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("action", choices=["invite", "users", "disable", "enable", "reset"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--admin", action="store_true", help="the invited person can invite others and control replays")
    a = ap.parse_args(argv)
    acc = Accounts(DB(db_file()))
    if a.action == "invite":
        print(f"Invite code (works once, for {INVITE_DAYS} days): {acc.invite(a.admin)}")
        return
    if a.action == "users":
        for u in acc.users():
            print(f"{u['name']}{' (admin)' if u['admin'] else ''}{' (disabled)' if u['disabled'] else ''}")
        return
    row = acc.db.one("SELECT id FROM users WHERE name = ?", ((a.name or "").lower(),))
    if row is None:
        raise SystemExit("no such user")
    if a.action == "reset":
        acc.set_password(row["id"], getpass.getpass("New password: "))
    else:
        acc.set_disabled(row["id"], a.action == "disable")
    print("done")


if __name__ == "__main__":
    main()
