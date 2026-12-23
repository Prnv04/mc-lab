"""NYSE calendar for the live app: the current session, half days, next open (cached; no network)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import pandas as pd

TZ = "America/New_York"


def ny_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=TZ)


@lru_cache(maxsize=8)
def _year(year: int) -> pd.DataFrame:
    import pandas_market_calendars as mcal

    s = mcal.get_calendar("NYSE").schedule(start_date=f"{year - 1}-12-15", end_date=f"{year + 1}-01-15")
    return pd.DataFrame({"open": s["market_open"].dt.tz_convert(TZ), "close": s["market_close"].dt.tz_convert(TZ)})


@dataclass(frozen=True)
class Session:
    date: pd.Timestamp  # naive midnight
    open: pd.Timestamp
    close: pd.Timestamp

    @property
    def minutes(self) -> int:
        return int((self.close - self.open) / pd.Timedelta(minutes=1))

    @property
    def half_day(self) -> bool:
        return self.minutes < 390


def current(now: pd.Timestamp | None = None) -> Session:
    """The session in progress, or the last one that opened when the market is closed."""
    now = now or ny_now()
    s = _year(now.year)
    s = s[s["open"] <= now]
    return Session(pd.Timestamp(s.index[-1]), s["open"].iloc[-1], s["close"].iloc[-1])


def next_open(now: pd.Timestamp | None = None) -> pd.Timestamp:
    now = now or ny_now()
    s = _year(now.year)["open"]
    return s[s > now].iloc[0]


def following(date: pd.Timestamp, n: int) -> list[pd.Timestamp]:
    """The next ``n`` sessions after ``date`` (naive midnights)."""
    d = pd.Timestamp(date).normalize()
    idx = _year(d.year).index.union(_year(d.year + 1).index)
    return [pd.Timestamp(x) for x in idx[idx > d][:n]]


def is_open(now: pd.Timestamp | None = None) -> bool:
    now = now or ny_now()
    c = current(now)
    return c.open <= now < c.close


@lru_cache(maxsize=1024)
def session_minutes(date: pd.Timestamp) -> int:
    """Length of the session on ``date`` (390, or 210 on a half day); 390 for a date that is not a session."""
    d = pd.Timestamp(date).normalize()
    s = _year(d.year)
    if d not in s.index:
        return 390
    return int((s.loc[d, "close"] - s.loc[d, "open"]) / pd.Timedelta(minutes=1))


def sessions_between(after: pd.Timestamp, before: pd.Timestamp) -> int:
    """Number of sessions strictly between two dates (how far stored history is behind)."""
    total = 0
    for y in range(after.year, before.year + 1):
        idx = _year(y).index
        idx = idx[idx.year == y]
        total += int(((idx > after) & (idx < before)).sum())
    return total


def status(now: pd.Timestamp | None = None) -> dict[str, Any]:
    now = now or ny_now()
    c, opened = current(now), is_open(now)
    return {"open": opened, "now": now.isoformat(), "next_open": next_open(now).isoformat(),
            "close": c.close.isoformat() if opened else None, "half_day": c.half_day}
