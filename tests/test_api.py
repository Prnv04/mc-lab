"""Phase 6: API routes, the advisor's hard constraints behind the API, streaming, and no broker calls."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mclab.api import daymodel  # noqa: E402
from mclab.api import services as sv  # noqa: E402
from mclab.api.app import AppState, create_app  # noqa: E402
from mclab.api.db import DB  # noqa: E402
from mclab.api.hub import Hub  # noqa: E402
from mclab.api.market import Market, ReplayClock  # noqa: E402
from mclab.config import path  # noqa: E402
from mclab.rl.rollout_advisor import Advice  # noqa: E402

HAVE_DATA = (path("data_processed") / "bars_1min" / "symbol=SPY.parquet").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="stored 1-minute bars not available")
SRC = Path(__file__).resolve().parents[1] / "src"


def _state(minute: float = 60.0) -> AppState:
    session = daymodel.sessions("SPY")[-1]
    clock = ReplayClock(session, speed=1.0, start_minute=minute)
    clock.pause()
    market = Market(clock)
    db = DB(":memory:")
    return AppState(market, db, Hub(), sv.Advisor(market, db, n_paths=512, n_rep=4))


@pytest.fixture(scope="module")
def client():
    if not HAVE_DATA:
        pytest.skip("stored 1-minute bars not available")
    st = _state()
    with TestClient(create_app(st, workers=False)) as c:
        c.state_obj = st
        yield c


@needs_data
def test_basic_routes(client):
    assert client.get("/health").json()["ok"]
    u = client.get("/universe").json()
    assert "SPY" in u["dev"] and "SPY" in u["with_intraday_data"]
    q = client.get("/quote/SPY").json()
    assert q["price"] > 0 and q["mode"] == "replay"
    b = client.get("/bars/SPY").json()["bars"]
    assert len(b) == 60 and b[-1]["close"] == pytest.approx(q["price"])
    assert client.get("/quote/NOPE").status_code == 404
    st = client.get("/status").json()
    assert st["replay"]["label"].startswith("REPLAY:")


@needs_data
def test_forecast_route(client):
    f = client.get("/forecast/SPY", params={"horizon": "eod", "n": 4096}).json()
    q = [f["price_quantiles"][k] for k in ("q0.05", "q0.25", "q0.5", "q0.75", "q0.95")]
    assert all(a <= b for a, b in zip(q, q[1:], strict=False))
    assert 0 < f["p_up"] < 1
    assert f["fan"][0]["p5"] == pytest.approx(f["price"]) and f["fan"][-1]["p95"] > f["price"]
    assert sum(f["histogram"]["counts"]) > 0
    # numerical and model error are reported separately
    assert set(f["numerical_se"]) and set(f["model_spread"])
    w = client.get("/forecast/SPY", params={"horizon": "1w", "n": 4096}).json()
    assert w["price_quantiles"]["q0.95"] - w["price_quantiles"]["q0.05"] > q[-1] - q[0]
    assert client.get("/forecast/SPY", params={"model": "nope"}).status_code == 422


@needs_data
def test_numerical_error_shrinks_model_spread_does_not():
    m = _state().market
    small = sv.forecast(m, "SPY", "eod", n=2048, seed=1)
    big = sv.forecast(m, "SPY", "eod", n=32768, seed=1)
    assert big["numerical_se"]["q0.95"] < small["numerical_se"]["q0.95"]
    assert big["model_spread"]["q0.95"] == pytest.approx(small["model_spread"]["q0.95"], rel=0.2)


@needs_data
def test_advisor_session_flow(client):
    r = client.post("/advisor/session", json={"ticker": "SPY", "shares": 100, "budget_usd": 10000, "risk": "high"})
    assert r.status_code == 200, r.text
    sid = r.json()["session_id"]
    rec = client.get(f"/advisor/{sid}/recommendation").json()
    assert rec["label"] in ("BUY", "SELL", "HOLD")
    assert rec["budget_left"] <= 10000 and rec["budget_left_after"] >= 0
    assert rec["gain_lo"] <= rec["gain"] <= rec["gain_hi"]
    assert rec["day_gain_lo"] <= rec["day_gain"] <= rec["day_gain_hi"]
    assert client.get(f"/advisor/{sid}/log").json()[0]["session_id"] == sid
    bad = client.post("/advisor/session", json={"ticker": "SPY", "shares": 10, "budget_usd": -1})
    assert bad.status_code == 422
    short = client.post("/advisor/session", json={"ticker": "SPY", "shares": 10, "budget_usd": 0, "allow_short": True})
    assert short.status_code == 422


@needs_data
def test_budget_is_hard_even_if_the_rollout_misbehaves(monkeypatch):
    """A (simulated) faulty rollout asking for a huge buy is projected: cumulative buys never exceed B_max."""
    st = _state(minute=0.0)
    s = st.advisor.create(sv.AdvisorSettings("SPY", 10, 3000.0, max_shares_per_trade=50))

    def greedy_buyer(spec, day, state, base, **kw):
        acts = np.array([0, 50, 1000])
        z = np.zeros(3)
        return Advice(1000, acts, np.array([0, 5.0, 9.0]), z, np.array([0, 9.0, 9.0]), 0.0, z, "buy everything")

    monkeypatch.setattr(sv, "advise", greedy_buyer)
    spent = 0.0
    for minute in range(0, 390, 5):
        st.market.replay.seek(minute)
        rec = st.advisor.recommend(s.id)
        if rec.get("action", 0) > 0:
            spent += rec["spend"]
        assert rec["budget_left_after" if "budget_left_after" in rec else "budget_left"] >= -1e-9
    assert spent <= 3000.0 + 1e-9
    assert s.b >= 0 and s.spent <= 3000.0 + 1e-9


@needs_data
@pytest.mark.parametrize(("target", "risk", "budget"), [("zero", "low", 0.0), ("zero", "high", 5000.0), ("initial", "high", 50000.0)])
def test_flat_mode_ends_at_the_target(target, risk, budget):
    """The last interval's advice closes the gap to the target, so following the app really ends the day flat."""
    st = _state(minute=300.0)
    s = st.advisor.create(sv.AdvisorSettings("SPY", 40, budget, eod_mode="flat", flat_target=target, risk=risk))
    for minute in (300, 340, 380):
        st.market.replay.seek(minute)
        st.advisor.recommend(s.id)
    st.market.replay.seek(386)
    rec = st.advisor.recommend(s.id)
    assert s.q == (0 if target == "zero" else 40) and rec["q_after"] == s.q
    assert "end-of-day target" in rec["reason"] and s.spent <= budget
    assert st.advisor.recommend(s.id) is rec  # once per interval


@needs_data
def test_flat_mode_says_so_when_the_budget_cannot_reach_the_target():
    st = _state(minute=386.0)
    s = st.advisor.create(sv.AdvisorSettings("SPY", 40, 1000.0, eod_mode="flat", flat_target="initial"))
    s.q = 10  # as if 30 shares had been sold during the day; 1,000 USD buys one SPY share
    rec = st.advisor.recommend(s.id)
    assert rec["action"] == 1 and "buys only 1 of the 30 needed" in rec["reason"] and s.spent <= 1000.0


@needs_data
def test_real_holdings_replace_the_assumed_ones(client):
    """The user skipped the trade: the next advice starts from what they hold, and the buy budget is not refilled."""
    adv, clock = client.state_obj.advisor, client.state_obj.market.replay
    r = client.post("/advisor/session", json={"ticker": "SPY", "shares": 100, "budget_usd": 0, "risk": "high"})
    sid = r.json()["session_id"]
    rec = client.get(f"/advisor/{sid}/recommendation").json()
    assert rec["label"] == "SELL" and rec["q_after"] < 100
    s = client.put(f"/advisor/{sid}/holdings", json={"shares": 100}).json()
    assert s["q"] == 100 and s["history"][-1]["q_after"] == 100 and s["history"][-1]["corrected"]
    assert client.get(f"/advisor/{sid}/recommendation").json()["shares"] == rec["shares"]  # same interval, same advice
    clock.seek(65)
    again = client.get(f"/advisor/{sid}/recommendation").json()
    clock.seek(60)
    assert again["q"] == 100 and again["label"] == "SELL"
    assert client.put(f"/advisor/{sid}/holdings", json={"shares": 5000}).status_code == 422  # beyond the plan
    assert client.put(f"/advisor/{sid}/holdings", json={"shares": -1}).status_code == 422
    assert client.put("/advisor/nope/holdings", json={"shares": 1}).status_code == 404
    assert client.delete(f"/advisor/{sid}").status_code == 200 and sid not in adv.sessions


@needs_data
def test_suggested_buys_stay_within_the_budget_whatever_the_user_reports():
    """Skipping buys must not refill the budget: the total the app suggests stays below B_max."""
    st = _state(minute=386.0)
    s = st.advisor.create(sv.AdvisorSettings("SPY", 40, 6000.0, eod_mode="flat", flat_target="initial"))
    s.q, total = 0, 0.0
    for _ in range(4):  # the last interval's trade is worked out again after each correction
        rec = st.advisor.recommend(s.id)
        total += rec["spend"]
        assert s.b >= 0 and total <= 6000.0 + 1e-9
        st.advisor.set_holdings(s.id, 0)
    assert total > 0


@needs_data
def test_large_positions_are_planned_in_lots():
    st = _state(minute=60.0)
    s = st.advisor.create(sv.AdvisorSettings("NVDA", 20_003, 50_000.0, risk="high"))
    assert s.spec.lot > 1 and len(s.dp.q_grid) <= 1600
    rec = st.advisor.recommend(s.id)
    assert rec["label"] == "SELL" and rec["shares"] % s.spec.lot == 0 and s.q >= 0
    assert st.advisor.create(sv.AdvisorSettings("SPY", 100, 10_000.0)).spec.lot == 1
    with pytest.raises(ValueError, match="lots of"):
        st.advisor.create(sv.AdvisorSettings("NVDA", 20_003, 0.0, max_shares_per_trade=1))


@needs_data
def test_paper_trading_outcome_logged():
    st = _state(minute=0.0)
    s = st.advisor.create(sv.AdvisorSettings("SPY", 50, 0.0, risk="high", interval_min=5))
    for minute in (0, 200, 390):
        st.market.replay.seek(minute)
        st.advisor.recommend(s.id)
    rows = st.db.recommendations(s.id)
    assert rows and all(r["close_price"] is not None for r in rows)
    assert st.db.record()["n"] == len(rows)


@needs_data
def test_lab_stream(client):
    r = client.post("/lab/run", json={"problem": "call_atm", "methods": ["antithetic", "control_variate"],
                                     "n_paths": 1024, "n_rep": 3})
    lines = [json.loads(x) for x in r.text.strip().splitlines()]
    assert [x["replication"] for x in lines] == [1, 2, 3]
    assert {m["method"] for m in lines[-1]["methods"]} == {"plain_mc", "antithetic", "control_variate"}
    bad = client.post("/lab/run", json={"problem": "call_atm", "methods": ["conditional_mc"]})
    assert bad.status_code == 422


@needs_data
def test_websocket_subscribe(client):
    with client.websocket_connect("/stream") as ws:
        ws.send_text(json.dumps({"subscribe": ["spy"]}))
        msg = json.loads(ws.receive_text())
        assert msg == {"type": "subscribed", "tickers": ["SPY"], "sessions": []}


@needs_data
def test_accuracy_route(client):
    a = client.get("/accuracy").json()
    assert "paper_trading" in a and "data_freshness" in a


def test_replay_clock_speed_and_seek():
    c = ReplayClock(pd.Timestamp("2026-12-11"), speed=60, start_minute=10)
    c.pause()
    assert c.minute() == pytest.approx(10)
    c.seek(400)
    assert c.minute() == 390
    c.set_speed(1000)
    assert c.speed == 60


def test_no_broker_trading_endpoints_in_source():
    """The app only advises: no trading/order endpoint or trading client anywhere in the package."""
    pat = re.compile(r"paper-api\.alpaca|api\.alpaca\.markets|alpaca\.trading|TradingClient|/v2/orders|submit_order")
    hits = [str(p) for p in SRC.rglob("*.py") if pat.search(p.read_text(encoding="utf-8"))]
    assert hits == []
