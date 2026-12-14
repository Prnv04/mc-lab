"""Where the current session's 1-minute bars come from: a replayed past session, or the live feed.

Replay (PLAN.md 9.5): a past session's stored bars are released minute by minute at
1x to 60x speed. Live: today's bars from the Alpaca market-data API (IEX feed, the
free real-time feed), polled by the ingest worker. Neither ever calls a trading endpoint.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mclab.api import daymodel

TZ = "America/New_York"
SESSION_MINUTES = 390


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


def ny_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=TZ)


def live_minute(now: pd.Timestamp | None = None) -> float:
    now = now or ny_now()
    m = (now - now.normalize() - pd.Timedelta(hours=9, minutes=30)) / pd.Timedelta(minutes=1)
    return float(np.clip(m, 0, SESSION_MINUTES))


class Market:
    """Bars of the current session for any ticker, in replay or live mode."""

    def __init__(self, replay: ReplayClock | None = None) -> None:
        self.replay = replay
        self._live: dict[str, pd.DataFrame] = {}
        self._lock = threading.Lock()
        self.live_updated: dict[str, pd.Timestamp] = {}

    @property
    def mode(self) -> str:
        return "replay" if self.replay is not None else "live"

    def session(self) -> pd.Timestamp:
        if self.replay is not None:
            return self.replay.session
        return ny_now().tz_localize(None).normalize()

    def minute(self) -> float:
        return self.replay.minute() if self.replay is not None else live_minute()

    def bars(self, ticker: str) -> pd.DataFrame:
        """Bars of the current session released so far (minute < current minute), columns minute/open/high/low/close/volume."""
        m = int(np.floor(self.minute()))
        if self.replay is not None:
            b = daymodel.full_bars(ticker)
            b = b[b["session"] == self.replay.session]
        else:
            with self._lock:
                b = self._live.get(ticker, pd.DataFrame(columns=["minute", "open", "high", "low", "close", "volume"]))
        return b[b["minute"] < m].reset_index(drop=True)

    def set_live_bars(self, ticker: str, bars: pd.DataFrame) -> None:
        with self._lock:
            self._live[ticker] = bars
            self.live_updated[ticker] = ny_now()

    def last_price(self, ticker: str) -> tuple[float, str]:
        """Last traded price (close of the last released minute) and where it came from."""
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


def fetch_live_bars(ticker: str, client) -> pd.DataFrame:  # pragma: no cover - network
    """Today's 1-minute IEX bars from the Alpaca market-data API, as session minutes."""
    now = ny_now()
    start = now.normalize() + pd.Timedelta(hours=9, minutes=30)
    frames = list(client.pages(ticker, start, now))
    if not frames:
        return pd.DataFrame(columns=["minute", "open", "high", "low", "close", "volume"])
    b = pd.concat(frames)
    ts = b["timestamp"].dt.tz_convert(TZ)
    b["minute"] = ((ts - start) / pd.Timedelta(minutes=1)).astype(int)
    b = b[(b["minute"] >= 0) & (b["minute"] < SESSION_MINUTES)]
    return b[["minute", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
