"""Yahoo Finance via ``yfinance``: daily bars, VIX family, option chains, earnings, intraday fallback."""

from __future__ import annotations

import logging
import time

import pandas as pd
import yfinance as yf

from mclab.data.sources._net import retry

log = logging.getLogger(__name__)
POLITE_DELAY = 1.0

VIX_COLUMNS = {"^VIX": "vix", "^VIX9D": "vix9d", "^VIX3M": "vix3m", "^VVIX": "vvix", "^GSPC": "gspc"}


def _history(symbol: str, **kw: object) -> pd.DataFrame:
    def call() -> pd.DataFrame:
        df = yf.Ticker(symbol).history(auto_adjust=True, actions=False, **kw)
        if df is None:
            raise RuntimeError("empty response")
        return df

    df = retry(call, f"yfinance {symbol}")
    time.sleep(POLITE_DELAY)
    return df


def completed_only(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop today's row until 16:15 New York: during the session Yahoo returns a partial day."""
    now = now or pd.Timestamp.now(tz="America/New_York")
    today = now.tz_localize(None).normalize()
    done = now >= now.normalize() + pd.Timedelta(hours=16, minutes=15)
    return df[(df["date"] < today) | ((df["date"] == today) & done)]


def daily(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Split/dividend adjusted daily OHLCV with a naive ``date`` column."""
    df = _history(symbol, start=start, end=end, interval="1d")
    if df.empty:
        return pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    df.insert(0, "symbol", symbol)
    return completed_only(df[["symbol", "date", "open", "high", "low", "close", "volume"]]).reset_index(drop=True)


def vix_family(start: str, end: str | None = None) -> pd.DataFrame:
    """Daily closes of ^VIX, ^VIX9D, ^VIX3M, ^VVIX, ^GSPC in one wide frame."""
    cols = {}
    for sym, name in VIX_COLUMNS.items():
        d = daily(sym, start, end)
        cols[name] = d.set_index("date")["close"]
    df = pd.DataFrame(cols)
    df.index.name = "date"
    return df.reset_index()


def intraday(symbol: str, interval: str, period: str) -> pd.DataFrame:
    """Fallback intraday bars (1m: last ~30 days in 7-day chunks, 5m: last 60 days)."""
    if interval == "1m":
        frames = []
        end = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1)
        for k in range(4):
            e = end - pd.Timedelta(days=7 * k)
            s = e - pd.Timedelta(days=7)
            frames.append(_history(symbol, start=s.strftime("%Y-%m-%d"), end=e.strftime("%Y-%m-%d"),
                                   interval="1m", prepost=False))
        df = pd.concat([f for f in frames if not f.empty]) if any(not f.empty for f in frames) else pd.DataFrame()
    else:
        df = _history(symbol, period=period, interval=interval, prepost=False)
    if df.empty:
        return pd.DataFrame(columns=["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    ts = "datetime" if "datetime" in df.columns else df.columns[0]
    df["timestamp"] = pd.to_datetime(df[ts], utc=True)
    df.insert(0, "symbol", symbol)
    df = df[["symbol", "timestamp", "open", "high", "low", "close", "volume"]]
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def pick_expiries(expiries: list[str], today: pd.Timestamp, n_short: int = 4, max_days: int = 400) -> list[str]:
    """Expiries spread over the term structure: the ``n_short`` nearest within 30 days, then the
    first expiry of each later calendar month up to ``max_days`` (Heston calibration needs maturities
    across the curve to identify kappa and theta, not only weeklies)."""
    dt = sorted(pd.Timestamp(e) for e in expiries)
    days = [(d - today.normalize()).days for d in dt]
    short = [d for d, n in zip(dt, days, strict=True) if 0 < n <= 30][:n_short]
    later, seen = [], set()
    for d, n in zip(dt, days, strict=True):
        if 30 < n <= max_days and (d.year, d.month) not in seen:
            seen.add((d.year, d.month))
            later.append(d)
    return [d.strftime("%Y-%m-%d") for d in short + later]


def option_chains(symbol: str) -> pd.DataFrame:
    """Snapshot of option expiries across the term structure (calls and puts) with bid/ask/IV."""
    tk = yf.Ticker(symbol)
    expiries = retry(lambda: tk.options, f"yfinance options {symbol}")
    frames = []
    for exp in pick_expiries(list(expiries), pd.Timestamp.now(tz="UTC").tz_localize(None)):
        ch = retry(lambda e=exp: tk.option_chain(e), f"yfinance chain {symbol} {exp}")
        for kind, part in (("call", ch.calls), ("put", ch.puts)):
            p = part.copy()
            p["type"] = kind
            p["expiry"] = pd.Timestamp(exp)
            frames.append(p)
        time.sleep(POLITE_DELAY)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df.columns = [str(c) for c in df.columns]
    df.insert(0, "symbol", symbol)
    df["snapshot_utc"] = pd.Timestamp.now(tz="UTC")
    keep = ["symbol", "snapshot_utc", "expiry", "type", "contractSymbol", "strike", "lastPrice", "bid",
            "ask", "volume", "openInterest", "impliedVolatility", "lastTradeDate"]
    return df[[c for c in keep if c in df.columns]]


def earnings_dates(symbol: str, limit: int = 12) -> pd.DataFrame:
    """Recent and upcoming earnings dates."""
    try:
        df = retry(lambda: yf.Ticker(symbol).get_earnings_dates(limit=limit), f"yfinance earnings {symbol}", tries=3)
    except Exception as exc:  # yfinance raises for ETFs or when the page format changes
        log.warning("earnings dates unavailable for %s: %s", symbol, exc)
        return pd.DataFrame(columns=["symbol", "date", "before_open"])
    if df is None or df.empty:
        return pd.DataFrame(columns=["symbol", "date", "before_open"])
    idx = pd.DatetimeIndex(df.index).tz_convert("America/New_York")
    out = pd.DataFrame({
        "symbol": symbol,
        "date": idx.tz_localize(None).normalize().astype("datetime64[ns]"),
        "before_open": idx.hour < 12,
    })
    return out.drop_duplicates("date").sort_values("date").reset_index(drop=True)
