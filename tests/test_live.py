"""Phase 8: calendar, stale data, stream reconnects, half days, and advice that pauses on old prices (no network)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from mclab.api import daymodel, livefeed, nyse  # noqa: E402
from mclab.api import market as mk  # noqa: E402
from mclab.api import services as sv  # noqa: E402
from mclab.api.db import DB  # noqa: E402
from mclab.config import path  # noqa: E402
from mclab.data.sources.yfinance_src import completed_only  # noqa: E402

needs_data = pytest.mark.skipif(not (path("data_processed") / "bars_1min" / "symbol=SPY.parquet").exists(),
                                reason="stored 1-minute bars not available")


def ny(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="America/New_York")


@pytest.fixture
def at(monkeypatch):
    """Set the wall clock seen by the live code."""
    now = {"t": ny("2026-12-14 11:00")}

    def clock() -> pd.Timestamp:
        return now["t"]

    monkeypatch.setattr(nyse, "ny_now", clock)
    monkeypatch.setattr(mk, "ny_now", clock)
    return lambda s: now.update(t=ny(s))


def test_calendar_sessions_half_days_and_weekends():
    assert nyse.current(ny("2026-12-14 08:00")).date == pd.Timestamp("2026-12-11")  # Monday before the open
    assert nyse.current(ny("2026-12-13 12:00")).date == pd.Timestamp("2026-12-11")  # Sunday
    assert nyse.is_open(ny("2026-12-24 12:59")) and not nyse.is_open(ny("2026-12-24 13:00"))
    assert nyse.current(ny("2026-12-24 12:00")).half_day
    assert nyse.next_open(ny("2026-12-24 14:00")) == ny("2026-12-28 09:30")  # Christmas and a weekend
    assert mk.live_minute(ny("2026-12-24 15:00")) == 210
    assert nyse.sessions_between(pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-29")) == 1


def test_minute_grid_fills_minutes_without_trades():
    b = pd.DataFrame({"minute": [1, 4], "open": [10.0, 12.0], "high": [10, 12], "low": [10, 12],
                      "close": [11.0, 12.0], "volume": [5, 6]})
    g = mk.minute_grid(b)
    assert g["minute"].tolist() == [0, 1, 2, 3, 4]
    assert g["close"].tolist() == [10.0, 11.0, 11.0, 11.0, 12.0] and g["volume"].sum() == 11


def test_freshness_reports_outage_quiet_symbol_and_closed_market(at):
    m = mk.Market()
    assert m.freshness("SPY")["stale"]  # nothing received yet, market open
    m.add_trade("SPY", 700.0, ny("2026-12-14 11:00"))
    assert "still loading" in m.freshness("SPY")["reason"]  # a trade, but not the morning's bars
    m.set_live_bars("SPY", pd.DataFrame(columns=mk.BAR_COLS))
    assert not m.freshness("SPY")["stale"]
    m.set_live_bars("AAPL", pd.DataFrame(columns=mk.BAR_COLS))
    assert "No trades in AAPL" in m.freshness("AAPL")["reason"]
    at("2026-12-14 11:03")
    assert "No live data for 3 min" in m.freshness("SPY")["reason"]
    at("2026-12-14 18:00")
    assert not m.freshness("SPY")["stale"]  # closed: old prices are expected
    at("2026-12-15 09:31")
    assert not m.freshness("SPY")["stale"]  # the first two minutes are not an outage


def test_live_bars_merge_and_new_day_clears_them(at):
    m = mk.Market()
    m.add_bar("SPY", ny("2026-12-14 09:30"), 1, 2, 1, 2, 10)
    m.set_live_bars("SPY", pd.DataFrame([[0, 1, 3, 1, 2.5, 20], [1, 2.5, 3, 2, 3, 5]], columns=mk.BAR_COLS))
    assert m.bars("SPY")["close"].tolist() == [2.5, 3.0]
    m.add_trade("SPY", 9.0, ny("2026-12-11 12:00"))  # yesterday's trade is ignored
    assert m.last_price("SPY")[0] == 3.0
    m.add_trade("SPY", 4.0, ny("2026-12-14 10:59"))
    assert m.last_price("SPY")[0] == 4.0
    at("2026-12-15 10:00")
    m.add_trade("SPY", 5.0, ny("2026-12-15 10:00"))
    assert "SPY" not in m._live and m.last_price("SPY")[0] == 5.0


class FakeWS:
    def __init__(self, script):
        self.script, self.sent = list(script), []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def send(self, x):
        self.sent.append(json.loads(x))

    def recv(self, timeout=None):
        if not self.script:
            raise ConnectionError("dropped")
        x = self.script.pop(0)
        return json.dumps(x)


OK = [[{"T": "success", "msg": "connected"}], [{"T": "success", "msg": "authenticated"}]]


def test_stream_reconnects_resubscribes_and_backfills(at):
    m = mk.Market()
    trade = [{"T": "t", "S": "BRK.B", "p": 500.0, "t": "2026-12-14T15:59:00Z"}]
    socks = [FakeWS([*OK, trade]), FakeWS([*OK, trade])]
    used, waits, gaps = [], [], []

    def connect(url, **kw):
        assert url.startswith("wss://stream.data.alpaca.markets/")  # market data only
        if not socks:
            feed.stop()
            raise ConnectionError("no more")
        used.append(socks.pop(0))
        return used[-1]

    feed = livefeed.LiveFeed(m, lambda: ["BRK-B"], connect=connect, is_open=lambda: True, sleep=waits.append)
    feed.on_connect = lambda: gaps.append(1)
    feed.run()
    assert len(used) == 2 and len(gaps) == 2
    assert all(w.sent[1] == {"action": "subscribe", "trades": ["BRK.B"], "bars": ["BRK.B"]} for w in used)
    assert len(waits) == 2 and waits[1] > waits[0]  # waits longer after each failure
    assert m.last_price("BRK-B")[0] == 500.0 and not feed.connected


def test_rejected_keys_back_off_slowly(at):
    waits = []

    def connect(url, **kw):
        if waits:
            feed.stop()
        return FakeWS([OK[0], [{"T": "error", "code": 402, "msg": "auth failed"}]])

    feed = livefeed.LiveFeed(mk.Market(), lambda: ["SPY"], connect=connect, is_open=lambda: True, sleep=waits.append)
    feed.run()
    assert waits[0] >= 0.75 * livefeed.MAX_BACKOFF_S and "auth failed" in feed.last_error


def test_unfinished_day_is_never_stored():
    d = pd.DataFrame({"date": pd.to_datetime(["2026-12-11", "2026-12-14"]), "close": [1.0, 2.0]})
    assert len(completed_only(d, ny("2026-12-14 15:00"))) == 1
    assert len(completed_only(d, ny("2026-12-14 16:20"))) == 2


def test_compress_keeps_total_and_shape():
    x = np.r_[np.full(195, 2.0), np.full(195, 1.0)]
    y = daymodel.compress(x, 210)
    assert len(y) == 210 and y.sum() == pytest.approx(x.sum()) and y[0] == pytest.approx(2 * y[-1])


@needs_data
def test_half_day_has_less_variance_and_ends_at_1300():
    half = daymodel.day_inputs("SPY", pd.Timestamp("2026-12-24"))
    full = daymodel.day_inputs("SPY", pd.Timestamp("2026-12-23"))
    assert len(half.minute_weights) == 210 and half.minute_weights.sum() == pytest.approx(1.0)
    assert half.members["har_rv_iv"]["var_oc"] < 0.6 * full.members["har_rv_iv"]["var_oc"]
    assert half.members["har_rv_iv"]["var_cc"] > 0
    assert any("half day" in n for n in half.notes)
    # only the half day itself is quieter, not the days that follow it
    days = nyse.following(pd.Timestamp("2026-12-23"), 2)
    assert days == [pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-28")]
    a, b = half.next_days(days)["har_rv_iv"]
    assert a == pytest.approx(half.members["har_rv_iv"]["var_cc"]) and b == half.normal["har_rv_iv"]["var_cc"] > a
    day = sv.build_day(half, 700.0, 5)
    assert day.n == 42 and day.var.sum() == pytest.approx(half.members["har_rv_iv"]["var_oc"])


@needs_data
def test_four_minute_interval_advises_to_the_close():
    """4 does not divide 390: the last interval is longer instead of the form option failing."""
    s = daymodel.sessions("SPY")[-1]
    c = mk.ReplayClock(s, start_minute=389.0)
    c.pause()
    m = mk.Market(c)
    adv = sv.Advisor(m, DB(":memory:"), n_paths=256, n_rep=2)
    sess = adv.create(sv.AdvisorSettings("SPY", 10, 1000.0, interval_min=4))
    assert sess.day.n == 97
    assert adv.recommend(sess.id)["label"] in ("BUY", "SELL", "HOLD")
    c.seek(390)
    assert adv.recommend(sess.id)["label"] == "CLOSED"


@needs_data
def test_rewound_replay_ends_the_session():
    s = daymodel.sessions("SPY")[-1]
    c = mk.ReplayClock(s, start_minute=100.0)
    c.pause()
    adv = sv.Advisor(mk.Market(c), DB(":memory:"), n_paths=256, n_rep=2)
    sess = adv.create(sv.AdvisorSettings("SPY", 10, 1000.0))
    adv.recommend(sess.id)
    c.seek(0)
    rec = adv.recommend(sess.id)
    assert rec["label"] == "CLOSED" and "rewound" in rec["reason"]
    assert adv.summary(sess.id)["history"][-1]["label"] == "CLOSED"  # a reloaded page sees that it ended
    c.seek(150)
    assert adv.recommend(sess.id)["label"] == "CLOSED"  # and it stays ended when the clock passes that point again


@needs_data
def test_advice_pauses_on_stale_prices_and_resumes(at):
    m = mk.Market()
    db = DB(":memory:")
    adv = sv.Advisor(m, db, n_paths=256, n_rep=2)
    px = daymodel.full_bars("SPY")["close"].iloc[-1]
    m.add_bar("SPY", ny("2026-12-14 10:58"), px, px, px, px, 100)
    with pytest.raises(ValueError, match="not available yet"):  # streamed bars only: the morning is missing
        adv.create(sv.AdvisorSettings("SPY", 10, 1000.0))
    with pytest.raises(ValueError, match="not available yet"):
        sv.forecast(m, "SPY")
    rng = np.random.default_rng(0)
    path_ = px * np.exp(np.cumsum(rng.normal(0, 5e-4, 90)))
    m.loader = lambda t: pd.DataFrame({"minute": range(90), "open": path_, "high": path_, "low": path_, "close": path_, "volume": 1.0})
    assert sv.forecast(m, "SPY", n=2048)["stats"]["sigma"] > 0.002  # a real remaining-day volatility
    m.add_trade("SPY", px, ny("2026-12-14 11:00"))
    s = adv.create(sv.AdvisorSettings("SPY", 10, 1000.0))
    assert adv.recommend(s.id)["label"] in ("BUY", "SELL", "HOLD")
    at("2026-12-14 11:06")
    rec = adv.recommend(s.id)
    assert rec["label"] == "PAUSED" and rec["shares"] == 0 and len(db.recommendations(s.id)) == 1
    m.add_trade("SPY", px, ny("2026-12-14 11:06"))
    assert adv.recommend(s.id)["label"] in ("BUY", "SELL", "HOLD")
    at("2026-12-14 16:00")
    assert adv.recommend(s.id)["label"] == "CLOSED"
    with pytest.raises(ValueError, match="market is closed"):
        adv.create(sv.AdvisorSettings("SPY", 10, 1000.0))


@needs_data
def test_a_restarted_server_resumes_live_sessions(at, tmp_path):
    px = float(daymodel.full_bars("SPY")["close"].iloc[-1])
    path_ = px * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 5e-4, 90)))

    def server() -> sv.Advisor:
        m = mk.Market()
        m.loader = lambda t: pd.DataFrame({"minute": range(90), "open": path_, "high": path_, "low": path_, "close": path_, "volume": 1.0})
        m.ensure("SPY")
        m.add_trade("SPY", px, ny("2026-12-14 11:00"))
        return sv.Advisor(m, DB(tmp_path / "x.sqlite"), n_paths=256, n_rep=2)

    one = server()
    a, b, stopped = (one.create(sv.AdvisorSettings("SPY", n, 1000.0, risk="high"), user_id=n) for n in (100, 50, 20))
    first = one.recommend(a.id)
    assert first["label"] == "SELL"
    one.recommend(b.id)
    one.set_holdings(b.id, 48)
    one.stop(stopped.id)

    two = server()
    assert two.resume() == 2 and two.resume() == 0
    assert set(two.sessions) == {a.id, b.id}
    x, y = two.sessions[a.id], two.sessions[b.id]
    assert (x.q, x.b, x.spent, x.last_t, x.user_id) == (a.q, a.b, a.spent, a.last_t, 100)
    assert x.spec == a.spec and np.array_equal(x.dp.V, a.dp.V)
    assert two.recommend(a.id) == first  # already advised in this interval: the same advice, not a second trade
    assert y.q == 48 and y.history[-1]["q_after"] == 48

    at("2026-12-15 11:00")  # the next day nothing is resumed
    three = server()
    assert three.resume() == 0 and not three.sessions


@needs_data
def test_resuming_is_tried_again_when_prices_are_not_there_yet(at, tmp_path, monkeypatch):
    m = mk.Market()
    adv = sv.Advisor(m, DB(tmp_path / "x.sqlite"))
    adv.db.add_session("s1", "2026-12-14", "live", "2026-12-14", "SPY",
                       {**sv.AdvisorSettings("SPY", 10, 0.0).__dict__, "S_open": 700.0}, 0)
    adv.db.save_state("s1", {"q": 9, "b": 0.0, "spent": 0.0, "last_t": 3})
    assert adv.resume() == 0 and adv.resumed_for is None  # no prices yet
    m.loader = lambda t: pd.DataFrame([[0, 700.0, 700.0, 700.0, 700.0, 1.0]], columns=mk.BAR_COLS)
    assert adv.resume() == 0  # waits before trying again
    monkeypatch.setattr(sv, "RESUME_RETRY_S", 0.0)
    adv.resume_after = 0.0
    assert adv.resume() == 1 and adv.sessions["s1"].q == 9


def test_backup_and_restore(tmp_path, monkeypatch):
    from mclab.workers import refresh, restore

    monkeypatch.setenv("MCLAB_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("MCLAB_DB", raising=False)
    f = refresh.db_file()
    db = DB(f)
    db.run("INSERT INTO prefs VALUES (1, 'before')")
    name = refresh.backup()
    db.run("UPDATE prefs SET data = 'after'")
    db.conn.close()
    restore.restore(name)
    assert DB(f).one("SELECT data FROM prefs")["data"] == "before"
    kept = list((tmp_path / "cache" / "backups").glob("replaced-*.sqlite"))
    assert len(kept) == 1 and DB(kept[0]).one("SELECT data FROM prefs")["data"] == "after"
    with pytest.raises(SystemExit):
        restore.restore("../api.sqlite")


def test_a_new_server_answers_clearly_before_its_data_arrives(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from mclab.api import insights
    from mclab.api.app import AppState, create_app
    from mclab.api.hub import Hub

    monkeypatch.setenv("MCLAB_DATA_DIR", str(tmp_path))
    insights.clear_caches()
    daymodel.clear_caches()
    m, db = mk.Market(), DB(":memory:")
    st = AppState(m, db, Hub(), sv.Advisor(m, db))
    st.refresh.running = "catch-up"
    with TestClient(create_app(st, workers=False)) as c:
        assert c.get("/status").json()["history"] == {"behind": 999, "updating": True}
        assert c.get("/universe/SPY").json()["state"] == "preparing"
        assert c.get("/accuracy").status_code == 200
        for url in ("/market", "/vix", "/quote/SPY", "/forecast/SPY", "/options/SPY"):
            r = c.get(url)
            assert r.status_code == 503 and "still being downloaded" in r.json()["detail"], url
    insights.clear_caches()
    daymodel.clear_caches()


def test_missing_history_is_caught_up_even_when_the_start_is_slow(monkeypatch):
    """A busy computer starts the scheduler late, and a sleeping one misses the nightly run."""
    import threading
    import time
    from types import SimpleNamespace

    from mclab.workers import scheduler as sch

    ran, runs = threading.Event(), []

    def run(reason):
        refresh.last_start = time.monotonic()
        runs.append(reason)
        ran.set()

    refresh = SimpleNamespace(run=run, behind=lambda: 3, behind_cached=lambda: 3, running=None, last_start=-1e9)
    monkeypatch.setattr(sch, "alert", lambda *a, **k: None)
    market = SimpleNamespace(mode="replay", freshness=lambda: {"stale": False})
    w = sch.Workers(SimpleNamespace(market=market, refresh=refresh))
    w.schedule_refresh()
    time.sleep(1.5)  # longer than the scheduler's default grace time
    w.sched.start()
    try:
        assert ran.wait(10) and runs == ["catch-up"]
        w.watch()  # just tried: no second run
        time.sleep(0.5)
        assert len(runs) == 1
        ran.clear()
        refresh.last_start = time.monotonic() - sch.RETRY_REFRESH_S - 1
        w.watch()
        assert ran.wait(10) and len(runs) == 2
    finally:
        w.sched.shutdown(wait=False)
