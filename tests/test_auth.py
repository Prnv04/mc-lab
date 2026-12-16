"""Phase 9: invite-only accounts, per-user data, rate limits and cross-site protection."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from mclab.api import auth, daymodel  # noqa: E402
from mclab.api import services as sv  # noqa: E402
from mclab.api.app import AppState, create_app  # noqa: E402
from mclab.api.db import DB  # noqa: E402
from mclab.api.hub import Hub  # noqa: E402
from mclab.api.market import Market, ReplayClock  # noqa: E402
from mclab.config import path  # noqa: E402

pytestmark = pytest.mark.skipif(not (path("data_processed") / "bars_1min" / "symbol=SPY.parquet").exists(),
                                reason="stored 1-minute bars not available")
PW = "a long test phrase"


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("MCLAB_AUTH", "on")
    monkeypatch.delenv("MCLAB_ORIGINS", raising=False)
    monkeypatch.setattr(auth, "N", 2**10)  # cheap hashing in tests
    clock = ReplayClock(daymodel.sessions("SPY")[-1], start_minute=60.0)
    clock.pause()
    m, db = Market(clock), DB(":memory:")
    st = AppState(m, db, Hub(), sv.Advisor(m, db, n_paths=256, n_rep=2))
    with TestClient(create_app(st, workers=False)) as c:
        c.st = st
        yield c


def join(server, name: str, admin: bool = False) -> TestClient:
    c = TestClient(server.app)
    r = c.post("/auth/signup", json={"code": server.st.accounts.invite(admin), "name": name, "password": PW})
    assert r.status_code == 200, r.text
    return c


def test_everything_needs_a_login(server):
    for url in ("/status", "/quote/SPY", "/market", "/accuracy", "/holdings", "/advisor/sessions", "/docs", "/openapi.json"):
        assert server.get(url).status_code == 401, url
    assert server.post("/lab/run", json={}).status_code == 401
    assert server.get("/health").status_code == 200
    assert server.get("/auth/status").json() == {"required": True, "user": None}
    with pytest.raises(WebSocketDisconnect) as e, server.websocket_connect("/stream"):
        pass
    assert e.value.code == 4401


def test_invite_codes_work_once_and_expire(server):
    acc = server.st.accounts
    code = acc.invite()
    assert server.post("/auth/signup", json={"code": "0000-0000-0000-0000", "name": "eve", "password": PW}).status_code == 400
    assert server.post("/auth/signup", json={"code": code, "name": "ann", "password": "short"}).status_code == 400
    assert server.post("/auth/signup", json={"code": code.upper(), "name": "Ann", "password": PW}).json()["name"] == "ann"
    assert server.post("/auth/signup", json={"code": code, "name": "bob", "password": PW}).status_code == 400
    old = acc.invite()
    server.st.db.run("UPDATE invites SET expires = 1 WHERE used_by IS NULL")
    assert server.post("/auth/signup", json={"code": old, "name": "bob", "password": PW}).status_code == 400


def test_secrets_are_stored_hashed_and_cookie_is_protected(server):
    code = server.st.accounts.invite()
    r = server.post("/auth/signup", json={"code": code, "name": "ann", "password": PW})
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    token = server.cookies[auth.COOKIE]
    dump = "\n".join(server.st.db.conn.iterdump())
    assert PW not in dump and code not in dump and token not in dump


def test_login_logout_password_change_and_disable(server):
    a = join(server, "ann")
    b = TestClient(server.app)
    assert b.post("/auth/login", json={"name": "ann", "password": "wrong password"}).status_code == 400
    assert b.post("/auth/login", json={"name": "ANN", "password": PW}).status_code == 200
    assert b.get("/status").status_code == 200
    assert a.post("/auth/password", json={"current": PW, "new": "another long phrase"}).status_code == 200
    assert a.get("/status").status_code == 200 and b.get("/status").status_code == 401  # other devices signed out
    assert a.post("/auth/logout").status_code == 200
    assert a.get("/status").status_code == 401
    c = TestClient(server.app)
    assert c.post("/auth/login", json={"name": "ann", "password": "another long phrase"}).status_code == 200
    server.st.accounts.set_disabled(1, True)
    assert c.get("/status").status_code == 401
    assert c.post("/auth/login", json={"name": "ann", "password": "another long phrase"}).status_code == 400


def test_users_cannot_see_each_others_data(server):
    a, b = join(server, "ann"), join(server, "bob")
    a.put("/holdings/SPY", json={"shares": 100, "budget_usd": 5000})
    a.put("/me/prefs", json={"budget_usd": 123, "interval_min": 2, "risk": "high"})
    assert a.get("/holdings").json()[0]["shares"] == 100 and b.get("/holdings").json() == []
    assert b.get("/me/prefs").json()["budget_usd"] == 10000
    b.delete("/holdings/SPY")
    assert len(a.get("/holdings").json()) == 1
    sid = a.post("/advisor/session", json={"ticker": "SPY", "shares": 10, "budget_usd": 1000}).json()["session_id"]
    assert len(a.get("/advisor/sessions").json()) == 1 and b.get("/advisor/sessions").json() == []
    for tail in ("", "/recommendation", "/outlook", "/log"):
        assert b.get(f"/advisor/{sid}{tail}").status_code == 404
    assert b.delete(f"/advisor/{sid}").status_code == 404
    with b.websocket_connect("/stream") as ws:
        ws.send_json({"subscribe": ["SPY", "../X"], "sessions": [sid]})
        assert ws.receive_json() == {"type": "subscribed", "tickers": ["SPY"], "sessions": []}
    assert a.delete(f"/advisor/{sid}").status_code == 200


def test_only_admins_invite_and_control_the_replay(server):
    boss, ann = join(server, "boss", admin=True), join(server, "ann")
    for call in (lambda c: c.post("/admin/invites"), lambda c: c.get("/admin/users"), lambda c: c.post("/replay", json={"speed": 10})):
        assert call(ann).status_code == 403 and call(boss).status_code == 200
    assert "password" not in boss.get("/admin/users").text
    assert boss.post("/admin/users/1/disable").status_code == 400  # not yourself
    assert boss.post("/admin/users/2/disable").status_code == 200
    assert ann.get("/status").status_code == 401


def test_other_sites_cannot_act_with_a_visitors_login(server):
    a = join(server, "ann")
    bad = {"origin": "https://evil.example"}
    assert a.put("/me/prefs", json={}, headers=bad).status_code == 403
    assert a.put("/me/prefs", json={}, headers={"origin": "http://localhost:3000"}).status_code == 200
    assert "access-control-allow-origin" not in a.get("/status", headers=bad).headers
    with pytest.raises(WebSocketDisconnect) as e, a.websocket_connect("/stream", headers=bad):
        pass
    assert e.value.code == 4403


def test_rate_limits(server):
    codes = [server.post("/auth/login", json={"name": "ann", "password": "guess"}).status_code for _ in range(12)]
    assert codes[:10] == [400] * 10 and codes[10:] == [429] * 2
    r = auth.RateLimit()
    assert [r.hit("x", "u", 2, 60) > 0 for _ in range(3)] == [False, False, True]
    assert r.hit("x", "other", 2, 60) == 0


def test_refuses_to_listen_publicly_without_logins():
    from mclab.api import __main__ as m

    assert m.is_loopback("127.0.0.1") and m.is_loopback("localhost")
    assert not m.is_loopback("0.0.0.0") and not m.is_loopback("example.com")


def test_advisor_sessions_per_user_are_capped(server):
    a = join(server, "ann")
    body = {"ticker": "SPY", "shares": 1, "budget_usd": 0}
    codes = [a.post("/advisor/session", json=body).status_code for _ in range(sv.MAX_PER_USER + 1)]
    assert codes == [200] * sv.MAX_PER_USER + [422]
