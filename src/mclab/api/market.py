"""Where the current session's 1-minute bars come from: a replayed past session, or the live feed.

Replay (PLAN.md 9.5): a past session's stored bars are released minute by minute at
1x to 60x speed. Live: trades and 1-minute bars from the Alpaca market-data stream (IEX,
the free real-time feed), with REST bars to fill gaps. Neither ever calls a trading endpoint.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mclab.api import daymodel, nyse
from mclab.api.nyse import TZ, ny_now

SESSION_MINUTES = 390


log = logging.getLogger(__name__)


@dataclass
class ReplayClock:
    """Session minute of a replayed day: ``start_minute`` at ``t0`` (wall clock), then ``speed`` minutes per minute."""

    session: pd.Timestamp
    speed: float = 1.0
    start_minute: float = 0.0
    t0: float = field(default_factory=time.monotonic)
    paused_at: float | None = None

    def minute(self) -> float:
        now = self.paused_at if self.paused_at is not None else time.monotonic()
        return float(min(self.start_minute + (now - self.t0) * self.speed / 60.0, SESSION_MINUTES))

    def set_speed(self, speed: float) -> None:
        self.start_minute, self.t0, self.speed = self.minute(), time.monotonic(), float(np.clip(speed, 1.0, 60.0))

    def seek(self, minute: float) -> None:
        self.start_minute, self.t0 = float(np.clip(minute, 0, SESSION_MINUTES)), time.monotonic()
        if self.paused_at is not None:
            self.paused_at = self.t0

    def pause(self) -> None:
        if self.paused_at is None:
            self.start_minute, self.t0 = self.minute(), time.monotonic()
            self.paused_at = self.t0

    def resume(self) -> None:
        if self.paused_at is not None:
            self.t0, self.paused_at = time.monotonic(), None


def live_minute(now: pd.Timestamp | None = None) -> float:
    """Minutes since the open of the current (or last) session, capped at its length (210 on a half day)."""
    now = now or ny_now()
    s = nyse.current(now)
    return float(np.clip((now - s.open) / pd.Timedelta(minutes=1), 0, s.minutes))


BAR_COLS = ["minute", "open", "high", "low", "close", "volume"]
STALE_FEED_S = 90.0  # no contact with the data provider
STALE_TRADE_S = 600.0  # contact, but no trade or bar in this symbol


def minute_grid(b: pd.DataFrame) -> pd.DataFrame:
    """Bars on a full minute grid from the open to the last bar: minutes without IEX trades repeat the last close."""
    if b.empty:
        return pd.DataFrame(columns=BAR_COLS)
    b = b.drop_duplicates("minute", keep="last").set_index("minute").sort_index()
    g = b.reindex(range(int(b.index[-1]) + 1))
    g["close"] = g["close"].ffill().fillna(b["open"].iloc[0])
    for c in ("open", "high", "low"):
        g[c] = g[c].fillna(g["close"])
    g["volume"] = g["volume"].fillna(0.0)
    return g.rename_axis("minute").reset_index()[BAR_COLS]


class Market:
    """Bars of the current session for any ticker, in replay or live mode."""

    def __init__(self, replay: ReplayClock | None = None) -> None:
        self.replay = replay
        self._live: dict[str, pd.DataFrame] = {}
        self._live_date: pd.Timestamp | None = None
        self._trades: dict[str, tuple[float, pd.Timestamp]] = {}
        self._last_bar: dict[str, pd.Timestamp] = {}  # end time of the last bar
        self._lock = threading.RLock()
        self.last_contact: pd.Timestamp | None = None  # last successful message or call
        self.fetched: dict[str, pd.Timestamp] = {}  # last REST backfill per ticker
        self.loader: Callable[[str], pd.DataFrame] | None = None  # fetches today's bars so far (set by the workers)
        self._load_lock = threading.Lock()
        self.snapshots: dict[str, dict] = {}
        self.snapshots_at: pd.Timestamp | None = None

    @property
    def mode(self) -> str:
        return "replay" if self.replay is not None else "live"

    def session(self) -> pd.Timestamp:
        """The session on screen. Live: today once the market has opened, else the last session."""
        if self.replay is not None:
            return self.replay.session
        return nyse.current().date

    def session_minutes(self) -> int:
        return SESSION_MINUTES if self.replay is not None else nyse.current().minutes

    def is_open(self) -> bool:
        return self.replay is not None or nyse.is_open()

    def minute(self) -> float:
        return self.replay.minute() if self.replay is not None else live_minute()

    def finished(self) -> bool:
        """The session on screen has ended."""
        return self.minute() >= self.session_minutes()

    def known_before(self) -> pd.Timestamp:
        """History strictly before this date may be shown: a session counts as history once it has ended."""
        return self.session() + pd.Timedelta(days=int(self.finished()))

    # ---------------------------------------------------------------- live data in
    def ready(self, ticker: str) -> bool:
        """Today's bars so far have been loaded. Streamed bars alone are not enough: they start when the stream
        does, and the missing morning would look like a day without volatility."""
        if self.replay is not None or not nyse.is_open() or live_minute() < 1:
            return True
        with self._lock:
            self._roll()
            return ticker in self.fetched

    def ensure(self, ticker: str) -> None:
        """Load today's bars now if they are missing; raises ValueError when that is not possible."""
        if self.ready(ticker):
            return
        with self._load_lock:
            if not self.ready(ticker) and self.loader is not None:
                try:
                    self.set_live_bars(ticker, self.loader(ticker))
                except Exception as e:
                    log.warning("loading %s failed: %s", ticker, e)
        if not self.ready(ticker):
            raise ValueError(f"today's {ticker} prices are not available yet; try again in a moment")

    def _roll(self) -> None:
        """Drop yesterday's live data when a new session starts."""
        d = nyse.current().date
        if self._live_date != d:
            self._live_date = d
            for store in (self._live, self._trades, self._last_bar, self.fetched, self.snapshots):
                store.clear()

    def set_live_bars(self, ticker: str, bars: pd.DataFrame, now: pd.Timestamp | None = None) -> None:
        """Merge REST bars into the session's bars (REST wins: it is the corrected record)."""
        now = now or ny_now()
        with self._lock:
            self._roll()
            self.last_contact = self.fetched[ticker] = now
            if bars.empty:
                return
            old = self._live.get(ticker)
            both = bars[BAR_COLS] if old is None else pd.concat([old, bars[BAR_COLS]])
            self._live[ticker] = minute_grid(both)
            end = nyse.current().open + pd.Timedelta(minutes=int(bars["minute"].max()) + 1)
            self._last_bar[ticker] = max(end, self._last_bar.get(ticker, end))

    def add_bar(self, ticker: str, ts: pd.Timestamp, o: float, h: float, lo: float, c: float, v: float) -> None:
        with self._lock:
            self._roll()
            s = nyse.current()
            self.last_contact = ny_now()
            minute = int((ts.tz_convert(TZ) - s.open) / pd.Timedelta(minutes=1))
            if not 0 <= minute < s.minutes:
                return
            row = pd.DataFrame([[minute, o, h, lo, c, v]], columns=BAR_COLS)
            old = self._live.get(ticker)
            self._live[ticker] = minute_grid(row if old is None else pd.concat([old, row]))
            end = s.open + pd.Timedelta(minutes=minute + 1)
            self._last_bar[ticker] = max(end, self._last_bar.get(ticker, end))

    def add_trade(self, ticker: str, price: float, ts: pd.Timestamp) -> None:
        with self._lock:
            self._roll()
            s = nyse.current()
            self.last_contact = ny_now()
            t = ts.tz_convert(TZ)
            old = self._trades.get(ticker)
            if price > 0 and s.open <= t <= s.close and (old is None or t >= old[1]):
                self._trades[ticker] = (price, t)

    # ---------------------------------------------------------------- live data out
    def freshness(self, ticker: str | None = None, now: pd.Timestamp | None = None) -> dict[str, Any]:
        """Is the live price current? ``reason`` is a plain sentence for the page when it is not."""
        if self.replay is not None:
            return {"stale": False, "age_s": None, "reason": None}
        now = now or ny_now()
        if not nyse.is_open(now) or (now - nyse.current(now).open).total_seconds() < 120:
            return {"stale": False, "age_s": None, "reason": None}
        contact = None if self.last_contact is None else (now - self.last_contact).total_seconds()
        if contact is None or contact > STALE_FEED_S:
            ago = "since the server started" if contact is None else f"for {max(int(contact // 60), 1)} min"
            return {"stale": True, "age_s": contact, "reason": f"No live data {ago}. Reconnecting."}
        if ticker is None:
            return {"stale": False, "age_s": contact, "reason": None}
        if not self.ready(ticker):
            return {"stale": True, "age_s": None, "reason": f"Today's {ticker} prices are still loading."}
        with self._lock:
            seen = [x for x in (self._last_bar.get(ticker), self._trades.get(ticker, (0, None))[1]) if x is not None]
        if not seen:
            return {"stale": True, "age_s": None, "reason": f"No trades in {ticker} received yet today."}
        age = (now - max(seen)).total_seconds()
        if age > STALE_TRADE_S:
            return {"stale": True, "age_s": age, "reason": f"Last {ticker} trade on IEX was {int(age // 60)} min ago."}
        return {"stale": False, "age_s": age, "reason": None}

    def bars(self, ticker: str) -> pd.DataFrame:
        """Bars of the current session released so far (minute < current minute), columns minute/open/high/low/close/volume."""
        m = int(np.floor(self.minute()))
        b = None
        if self.replay is None:
            with self._lock:
                self._roll()
                b = self._live.get(ticker)
        if b is None:  # replay, or a live session already in the stored history
            b = daymodel.full_bars(ticker)
            b = b[b["session"] == self.session()]
        return b[b["minute"] < m].reset_index(drop=True)

    def last_price(self, ticker: str) -> tuple[float, str]:
        """Last traded price (close of the last released minute, or a newer live trade) and where it came from."""
        if self.replay is None:
            with self._lock:
                self._roll()
                trade = self._trades.get(ticker)
                bar_end = self._last_bar.get(ticker)
            if trade and (bar_end is None or trade[1] >= bar_end):
                return trade[0], f"IEX trade {trade[1].strftime('%H:%M:%S')}"
        b = self.bars(ticker)
        if len(b):
            return float(b["close"].iloc[-1]), f"{self.mode} minute {int(b['minute'].iloc[-1])}"
        if self.replay is not None:
            first = daymodel.full_bars(ticker)
            first = first[first["session"] == self.replay.session]
            return float(first["open"].iloc[0]), "replay open"
        sess = daymodel.sessions(ticker)
        last = daymodel.full_bars(ticker)
        return float(last[last["session"] == sess[-1]]["close"].iloc[-1]), f"last stored close {sess[-1].date()}"

    def open_price(self, ticker: str) -> float | None:
        b = self.bars(ticker)
        if len(b):
            return float(b["open"].iloc[0])
        if self.replay is not None:
            return self.last_price(ticker)[0]
        return None


def five_minute_rv(bars: pd.DataFrame) -> float:
    """Sum of squared 5-minute log returns from the open over the complete 5-minute blocks so far (as in E4)."""
    if len(bars) < 5:
        return 0.0
    k = len(bars) // 5
    p = np.concatenate([[bars["open"].iloc[0]], bars["close"].to_numpy()[4: 5 * k: 5]])
    return float(np.sum(np.diff(np.log(p)) ** 2))


def fetch_live_bars(ticker: str, client) -> pd.DataFrame:
    """The current session's 1-minute IEX bars from the Alpaca market-data API, as session minutes."""
    s = nyse.current()
    frames = list(client.pages(ticker, s.open, min(ny_now(), s.close), tries=2))
    if not frames:
        return pd.DataFrame(columns=BAR_COLS)
    b = pd.concat(frames)
    b["minute"] = ((b["timestamp"].dt.tz_convert(TZ) - s.open) / pd.Timedelta(minutes=1)).astype(int)
    b = b[(b["minute"] >= 0) & (b["minute"] < s.minutes)]
    return b[BAR_COLS].reset_index(drop=True)
