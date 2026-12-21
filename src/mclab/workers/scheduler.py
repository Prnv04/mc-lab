"""Background workers (APScheduler, NYSE-calendar aware), PLAN.md Phases 6 and 8.

* ``stream`` (live): the Alpaca market-data websocket for the active symbols (viewed or
  held in an advisor session, at most 30); reconnects by itself.
* ``ingest`` (live): REST 1-minute bars to fill gaps: for a new symbol, after a reconnect,
  every 30 s while the stream is down, and every 5 min as a correction.
* ``snapshots`` (live): latest prices of the index on the Market page, every 60 s while viewed.
* ``ticks``: every second, pushes a tick when a symbol's price or minute changed.
* ``forecast``: the rest-of-day forecast of each active symbol every 5 session minutes.
* ``advisor``: each advisor session's recommendation at the start of each of its intervals.
* ``nightly`` (live): the data refresh after the close, in its own process; ``watch`` starts a
  catch-up if sessions are still missing, for example because the computer was asleep.

Heavy work runs in the scheduler's thread pool, never on the API's event loop.
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import TYPE_CHECKING, Any

import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler

from mclab.api import nyse
from mclab.api.livefeed import LiveFeed
from mclab.api.market import fetch_live_bars
from mclab.config import load_config, universe
from mclab.workers.alerts import alert, clear
from mclab.workers.refresh import has_history

if TYPE_CHECKING:
    from mclab.api.app import AppState

log = logging.getLogger(__name__)
logging.getLogger("apscheduler.scheduler").setLevel(logging.ERROR)  # "skipped: already running" is expected
MAX_STREAMED = 30
POLL_DOWN_S, POLL_UP_S = 30.0, 300.0
RETRY_REFRESH_S = 2 * 3600.0  # at most one automatic catch-up in this time


class Workers:
    def __init__(self, state: AppState) -> None:
        self.s = state
        self.sched = BackgroundScheduler(job_defaults={"coalesce": True, "max_instances": 1}, timezone="UTC")
        self.last_tick: dict[str, tuple] = {}
        self.last_fc_bucket: dict[str, tuple] = {}
        self.last_adv: dict[str, tuple] = {}
        self.client: Any = None
        self.stale_min = 0
        self.refresh_on = False
        self.last_snap = ("", -1e9)
        self.refetch_before: pd.Timestamp | None = None  # bars fetched before this are refetched (after a reconnect)
        self.feed: LiveFeed | None = None
        if state.market.mode == "live":
            from mclab.data.sources.alpaca import keys_available
            if keys_available():
                state.market.loader = lambda tk: fetch_live_bars(tk, self._client())
                self.feed = LiveFeed(state.market, self.active_symbols)
                self.feed.on_connect = self._reconnected

    def active_symbols(self) -> list[str]:
        held = {a.settings.ticker for a in list(self.s.advisor.sessions.values()) if not a.closed}
        base = {load_config()["universe"]["market_factor"]} if self.s.market.mode == "live" else set()  # keeps the stream up
        subs = self.s.hub.subscribed_tickers() - held - base
        return (sorted(base) + sorted(held - base) + sorted(subs))[:MAX_STREAMED]  # holdings before viewed symbols

    def _reconnected(self) -> None:
        self.refetch_before = nyse.ny_now()

    def _client(self) -> Any:
        if self.client is None:
            from mclab.data.sources.alpaca import AlpacaBars, keys_available
            if keys_available():
                self.client = AlpacaBars(max_calls_per_min=100, feed="iex", adjustment="raw")
        return self.client

    # ---------------------------------------------------------------- jobs
    def needs_fetch(self, ticker: str, now: pd.Timestamp) -> bool:
        last = self.s.market.fetched.get(ticker)
        if last is None or last < nyse.current(now).open:
            return True
        if not nyse.is_open(now):
            return last < nyse.current(now).close  # once more after the close
        if self.refetch_before is not None and last < self.refetch_before:
            return True
        up = self.feed is not None and self.feed.connected
        return (now - last).total_seconds() > (POLL_UP_S if up else POLL_DOWN_S)

    def ingest(self) -> None:
        if self.s.market.mode != "live" or self._client() is None:
            return
        now = nyse.ny_now()
        for tk in self.active_symbols():
            if not self.needs_fetch(tk, now):
                continue
            try:
                self.s.market.set_live_bars(tk, fetch_live_bars(tk, self.client))
            except Exception as e:
                log.warning("ingest %s failed: %s", tk, e)

    def snapshots(self) -> None:
        m = self.s.market
        if m.mode != "live" or not nyse.is_open() or self._client() is None:
            return
        wanted = [i for i, t in list(self.s.market_viewed.items()) if time.monotonic() - t < 300]
        symbols = sorted({x for i in wanted for x in universe(i)})
        key, now = ",".join(sorted(wanted)), time.monotonic()
        if not symbols or (key == self.last_snap[0] and now - self.last_snap[1] < 55):
            return
        self.last_snap = (key, now)
        try:
            m.snapshots = self.client.snapshots(symbols)
            m.snapshots_at = nyse.ny_now()
        except Exception as e:
            log.warning("snapshots failed: %s", e)

    def ticks(self) -> None:
        m = self.s.market
        day = str(m.session().date())
        for tk in self.active_symbols():
            minute = int(math.floor(m.minute()))
            try:
                price, src = m.last_price(tk)
                if self.last_tick.get(tk) == (day, minute, price):
                    continue
                self.last_tick[tk] = (day, minute, price)
                self.s.hub.publish({"type": "tick", "ticker": tk, "minute": minute, "price": price, "source": src,
                                    "mode": m.mode, "session": day})
            except Exception as e:
                log.warning("tick %s failed: %s", tk, e)
        if m.replay is not None:
            self.s.hub.publish({"type": "replay", "minute": m.minute(), "speed": m.replay.speed,
                                "session": day, "paused": m.replay.paused_at is not None})

    def forecasts(self) -> None:
        m = self.s.market
        bucket = (m.session(), int(m.minute()) // 5)
        for tk in self.active_symbols():
            if self.last_fc_bucket.get(tk) == bucket or m.freshness(tk)["stale"] or not has_history(tk):
                continue
            try:
                fc = self.s.forecast_cached(tk, "eod", "ensemble", 8192)
                self.last_fc_bucket[tk] = bucket
                self.s.hub.publish({"type": "forecast", "ticker": tk, "forecast": fc})
            except Exception as e:
                log.warning("forecast %s failed: %s", tk, e)

    def advisor(self) -> None:
        adv, m = self.s.advisor, self.s.market
        adv.resume()
        for sid, sess in list(adv.sessions.items()):
            if sess.closed:
                continue
            same_day = m.session() == sess.session
            t = min(adv.decision_index(sess), sess.day.n - 1)
            if same_day and t == sess.last_t and m.minute() < m.session_minutes():
                continue
            try:
                rec = adv.recommend(sid)
                key = (rec["label"], rec.get("t"), rec["reason"] if rec["label"] == "PAUSED" else None)
                if self.last_adv.get(sid) == key:
                    continue
                self.last_adv[sid] = key
                self.s.hub.publish({"type": "recommendation", "session_id": sid, "ticker": sess.settings.ticker,
                                    "recommendation": rec})
            except Exception as e:
                log.warning("advisor %s failed: %s", sid, e)

    def watch(self) -> None:
        """Alert the operator when the live feed or the stored history needs attention."""
        if self.s.market.freshness()["stale"]:
            self.stale_min += 1
            if self.stale_min >= 5:
                alert("no live market data for 5 minutes during the session", key="feed")
        else:
            self.stale_min = 0
            clear("feed")
        behind = self.s.refresh.behind_cached()
        if behind > 1 and self.s.refresh.running is None:
            alert(f"stored history is {behind} sessions behind", key="history")
        # the computer may have been asleep at 18:30, or the last refresh may have failed
        if (behind > 0 and self.refresh_on and self.s.refresh.running is None
                and time.monotonic() - self.s.refresh.last_start > RETRY_REFRESH_S):
            self.catch_up()

    def catch_up(self) -> None:
        # no grace limit: on a busy computer the default (1 second) would silently drop the job
        self.sched.add_job(self.s.refresh.run, args=["catch-up"], id="catch-up", replace_existing=True,
                           next_run_time=pd.Timestamp.now(tz="UTC"), misfire_grace_time=None)

    def nightly(self) -> None:
        self.s.refresh.run("nightly")

    def start(self) -> None:
        self.sched.add_job(self.ticks, "interval", seconds=1, id="ticks")
        self.sched.add_job(self.forecasts, "interval", seconds=2, id="forecast")
        self.sched.add_job(self.advisor, "interval", seconds=1, id="advisor")
        if self.s.market.mode == "live":
            now = pd.Timestamp.now(tz="UTC")
            self.sched.add_job(self.ingest, "interval", seconds=2, id="ingest", next_run_time=now)
            self.sched.add_job(self.watch, "interval", seconds=60, id="watch")
            self.sched.add_job(self.snapshots, "interval", seconds=2, id="snapshots", next_run_time=now)
            if os.environ.get("MCLAB_REFRESH", "on") == "off":  # tests of the deployment setup
                log.warning("data refresh is off")
            else:
                self.schedule_refresh()
            if self.feed is not None:
                self.feed.start()
        self.sched.start()

    def schedule_refresh(self) -> None:
        self.refresh_on = True
        # 18:30 New York: the full-market history is complete and Yahoo has the final daily bar
        self.sched.add_job(self.nightly, "cron", day_of_week="mon-fri", hour=18, minute=30, timezone=nyse.TZ,
                           id="nightly", misfire_grace_time=3600)
        if self.s.refresh.behind() > 0:
            self.catch_up()

    def stop(self) -> None:
        if self.feed is not None:
            self.feed.stop()
        self.sched.shutdown(wait=False)
