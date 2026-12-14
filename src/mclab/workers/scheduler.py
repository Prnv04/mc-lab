"""Background workers (APScheduler, NYSE-calendar aware), PLAN.md Phase 6.

* ``ingest``: live mode only, during the session: today's 1-minute IEX bars for the
  active symbols (subscribed or held in an advisor session, at most 30) from the
  Alpaca market-data API every 60 s, well within 200 calls per minute.
* ``ticks``: every second, pushes a price tick when a symbol's last minute changes.
* ``forecast``: the rest-of-day forecast of each active symbol every 5 session minutes.
* ``advisor``: each advisor session's recommendation at the start of each of its intervals.
* ``replay``: the replay clock drives all of the above through the same code path.

Heavy work runs in the scheduler's thread pool, never on the API's event loop.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler

from mclab.api.market import SESSION_MINUTES, fetch_live_bars, ny_now

if TYPE_CHECKING:
    from mclab.api.app import AppState

log = logging.getLogger(__name__)
logging.getLogger("apscheduler.scheduler").setLevel(logging.ERROR)  # "skipped: already running" is expected
MAX_STREAMED = 30


def nyse_status(now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Whether NYSE is open now, and the next open / close (half days included)."""
    import pandas_market_calendars as mcal

    now = now or ny_now()
    cal = mcal.get_calendar("NYSE")
    sched = cal.schedule(start_date=(now - pd.Timedelta(days=1)).date(), end_date=(now + pd.Timedelta(days=10)).date())
    opens = sched["market_open"].dt.tz_convert("America/New_York")
    closes = sched["market_close"].dt.tz_convert("America/New_York")
    is_open = bool(((opens <= now) & (now < closes)).any())
    nxt = opens[opens > now]
    cur_close = closes[(opens <= now) & (now < closes)]
    return {"open": is_open, "now": now.isoformat(), "next_open": nxt.iloc[0].isoformat() if len(nxt) else None,
            "close": cur_close.iloc[0].isoformat() if len(cur_close) else None}


class Workers:
    def __init__(self, state: AppState) -> None:
        self.s = state
        self.sched = BackgroundScheduler(job_defaults={"coalesce": True, "max_instances": 1}, timezone="UTC")
        self.last_minute: dict[str, int] = {}
        self.last_fc_bucket: dict[str, int] = {}
        self.client = None

    def active_symbols(self) -> list[str]:
        held = {a.settings.ticker for a in self.s.advisor.sessions.values() if not a.closed}
        subs = self.s.hub.subscribed_tickers()
        return sorted(held | subs)[:MAX_STREAMED]

    # ---------------------------------------------------------------- jobs
    def ingest(self) -> None:  # pragma: no cover - network
        if self.s.market.mode != "live" or not nyse_status()["open"]:
            return
        if self.client is None:
            from mclab.data.sources.alpaca import AlpacaBars, keys_available
            if not keys_available():
                return
            self.client = AlpacaBars(max_calls_per_min=100, feed="iex", adjustment="raw")
        for tk in self.active_symbols():
            try:
                self.s.market.set_live_bars(tk, fetch_live_bars(tk, self.client))
            except Exception as e:
                log.warning("ingest %s failed: %s", tk, e)

    def ticks(self) -> None:
        m = self.s.market
        for tk in self.active_symbols():
            minute = int(math.floor(m.minute()))
            if self.last_minute.get(tk) == minute:
                continue
            self.last_minute[tk] = minute
            try:
                price, src = m.last_price(tk)
                b = m.bars(tk)
                self.s.hub.publish({"type": "tick", "ticker": tk, "minute": minute, "price": price, "source": src,
                                    "open": float(b["open"].iloc[0]) if len(b) else None, "mode": m.mode,
                                    "session": str(m.session().date())})
            except Exception as e:
                log.warning("tick %s failed: %s", tk, e)
        if m.replay is not None:
            self.s.hub.publish({"type": "replay", "minute": m.minute(), "speed": m.replay.speed,
                                "session": str(m.replay.session.date()), "paused": m.replay.paused_at is not None})

    def forecasts(self) -> None:
        bucket = int(self.s.market.minute()) // 5
        for tk in self.active_symbols():
            if self.last_fc_bucket.get(tk) == bucket:
                continue
            try:
                fc = self.s.forecast_cached(tk, "eod", "ensemble", 8192)
                self.last_fc_bucket[tk] = bucket
                self.s.hub.publish({"type": "forecast", "ticker": tk, "forecast": fc})
            except Exception as e:
                log.warning("forecast %s failed: %s", tk, e)

    def advisor(self) -> None:
        adv = self.s.advisor
        for sid, sess in list(adv.sessions.items()):
            if sess.closed:
                continue
            t = adv.decision_index(sess)
            if t <= sess.last_t and t < sess.day.n:
                continue
            if self.s.market.minute() >= SESSION_MINUTES or t < sess.day.n:
                try:
                    rec = adv.recommend(sid)
                    self.s.hub.publish({"type": "recommendation", "session_id": sid, "ticker": sess.settings.ticker,
                                        "recommendation": rec})
                except Exception as e:
                    log.warning("advisor %s failed: %s", sid, e)

    def start(self) -> None:
        self.sched.add_job(self.ticks, "interval", seconds=1, id="ticks")
        self.sched.add_job(self.forecasts, "interval", seconds=2, id="forecast")
        self.sched.add_job(self.advisor, "interval", seconds=1, id="advisor")
        self.sched.add_job(self.ingest, "interval", seconds=60, id="ingest", next_run_time=pd.Timestamp.now(tz="UTC"))
        self.sched.start()

    def stop(self) -> None:
        self.sched.shutdown(wait=False)


