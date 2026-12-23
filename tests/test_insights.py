"""Phase 7b views: no look-ahead, simulation and model error kept apart, keys never exposed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mclab.api import daymodel, insights  # noqa: E402
from mclab.api import services as sv  # noqa: E402
from mclab.api.app import AppState, create_app  # noqa: E402
from mclab.api.db import DB  # noqa: E402
from mclab.api.hub import Hub  # noqa: E402
from mclab.api.market import Market, ReplayClock  # noqa: E402
from mclab.config import path, universe  # noqa: E402

HAVE_DATA = (path("data_processed") / "bars_1min" / "symbol=SPY.parquet").exists()
HAVE_MARKET = (path("data_raw") / "yfinance" / "daily_market" / "sp100.parquet").exists()
HAVE_CHAIN = bool(list((path("data_raw") / "yfinance" / "options" / "symbol=SPY").glob("*.parquet")))


@pytest.fixture(scope="module")
def client():
    if not HAVE_DATA:
        pytest.skip("stored 1-minute bars not available")
    clock = ReplayClock(daymodel.sessions("SPY")[-1], start_minute=60.0)
    clock.pause()
    market, db = Market(clock), DB(":memory:")
    with TestClient(create_app(AppState(market, db, Hub(), sv.Advisor(market, db, 512, 4)), workers=False)) as c:
        yield c


def test_index_universe_is_read_from_the_snapshot():
    assert {"AAPL", "JPM"} <= set(universe("sp100"))
    with pytest.raises(KeyError):
        universe("nope")


@pytest.mark.parametrize(("v", "label"), [(12, "calm"), (15, "normal"), (25, "normal"), (25.1, "stressed")])
def test_regime(v, label):
    assert insights.regime(v) == label


def test_key_status_never_returns_values(client, monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "do-not-leak-a")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "do-not-leak-b")
    r = client.get("/settings/status")
    assert r.json()["keys"] == {"alpaca_market_data": True} and "do-not-leak" not in r.text


@pytest.mark.skipif(not HAVE_DATA, reason="stored 1-minute bars not available")
def test_after_the_close_the_finished_session_is_used():
    """Before the close nothing may include the session on screen; once it has ended, everything should."""
    s = daymodel.sessions("SPY")
    day, nxt = s[-6], s[-5]
    clock = ReplayClock(day, start_minute=389.0)
    clock.pause()
    m = Market(clock)
    before = sv.forecast(m, "SPY", "1d", "har_rv_iv", n=2048)
    assert insights.yesterday("SPY", m.known_before())["session"] == str(s[-7].date())
    assert insights.vix_view(m.known_before())["asof"] < str(day.date())
    clock.seek(390)
    after = sv.forecast(m, "SPY", "1d", "har_rv_iv", n=2048)
    assert insights.yesterday("SPY", m.known_before())["session"] == str(day.date())
    assert insights.vix_view(m.known_before())["asof"] == str(day.date())
    old, new = (daymodel.day_inputs("SPY", d).normal["har_rv_iv"]["var_cc"] for d in (day, nxt))
    assert before["member_variance"]["har_rv_iv"] == pytest.approx(old, rel=0.05) and old != new
    assert after["member_variance"]["har_rv_iv"] == pytest.approx(new)
    assert any("includes the session that just ended" in x for x in after["notes"])


@pytest.mark.skipif(not HAVE_DATA, reason="stored 1-minute bars not available")
def test_dollar_var_is_the_distance_to_the_five_percent_price(client):
    f = client.get("/forecast/SPY", params={"horizon": "1m", "n": 4096}).json()
    assert f["price"] - f["var95_usd_per_share"] == pytest.approx(f["price_quantiles"]["q0.05"], rel=1e-3)
    assert f["es95_usd_per_share"] > f["var95_usd_per_share"]


def test_vix_uses_only_completed_sessions(client):
    s = client.get("/status").json()["session"]
    v = client.get("/vix").json()
    assert v["asof"] < s and v["history"][-1]["date"] == v["asof"]
    assert v["inverted"] == (v["vix"] > v["vix3m"])


@pytest.mark.skipif(not HAVE_MARKET, reason="S&P 100 daily bars not downloaded")
def test_market_uses_only_completed_sessions(client):
    s = client.get("/status").json()["session"]
    m = client.get("/market").json()
    assert m["asof"] < s and len(m["rows"]) > 90
    for r in m["rows"]:
        assert r["lo90"] < r["close"] < r["hi90"] and 0.4 < r["p_up"] < 0.5 and r["dollar_volume"] > 0


def test_yesterday_is_the_previous_session(client):
    y = client.get("/forecast/SPY/yesterday").json()
    prev = daymodel.sessions("SPY")[-2]
    b = daymodel.full_bars("SPY")
    assert y["session"] == str(prev.date())
    assert y["close"] == pytest.approx(b.loc[b["session"] == prev, "close"].iloc[-1])
    assert y["realized"][-1] == {"minute": 390, "price": pytest.approx(y["close"])}
    assert y["inside_90"] == (y["quantiles"]["p5"] <= y["close"] <= y["quantiles"]["p95"])


@pytest.mark.skipif(not HAVE_CHAIN, reason="no stored option chain")
def test_options_mc_agrees_with_black_scholes(client):
    pytest.importorskip("torch")
    o = client.get("/options/SPY").json()
    z = np.array([(r["mc"] - r["bs"]) / r["mc_se"] for r in o["rows"]])
    assert len(z) >= 5 and np.abs(z).max() < 5
    assert pd.Timestamp(o["spot_date"]) <= pd.Timestamp(o["snapshot"])
    assert client.get("/options/SPY?expiry=2001-01-01").status_code == 422


def test_outlook_hold_matches_its_definition(client):
    body = {"ticker": "SPY", "shares": 50, "budget_usd": 5000, "risk": "high"}
    sid = client.post("/advisor/session", json=body).json()["session_id"]
    o = client.get(f"/advisor/{sid}/outlook").json()
    assert sum(o["hold"]["counts"]) == sum(o["follow"]["counts"]) == o["n_paths"]
    assert o["follow"]["std"] < o["hold"]["std"]  # with zero drift the advice can only cut risk
    assert abs(o["hold"]["mean"]) < 0.05 * o["hold"]["std"]  # zero drift
    assert client.get("/advisor/nope/outlook").status_code == 404


def test_advisor_stops_when_the_day_changes():
    if not HAVE_DATA:
        pytest.skip("stored 1-minute bars not available")
    days = daymodel.sessions("SPY")
    clock = ReplayClock(days[-1], start_minute=30.0)
    clock.pause()
    market, db = Market(clock), DB(":memory:")
    adv = sv.Advisor(market, db, 512, 4)
    sess = adv.create(sv.AdvisorSettings("SPY", 20, 1000.0))
    assert adv.recommend(sess.id)["label"] != "CLOSED"
    n, clock.session = len(sess.history), days[-2]
    clock.seek(200)
    r = adv.recommend(sess.id)
    assert r["label"] == "CLOSED" and r["action"] == 0 and len(sess.history) == n
    with pytest.raises(ValueError, match="another day"):
        insights.pnl_outlook(sess, market)
