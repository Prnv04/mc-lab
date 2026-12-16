"""Daily modelling panel: returns, 5-minute realized variance and VIX, per ticker.

Realized variance (RV) comes from two sources: the TAQ 5-minute measures
imported from the owner's Volatility project (history up to early 2025) and
5-minute returns built here from the cleaned Alpaca 1-minute bars (the last two
years). Where both exist the Alpaca value is used, so the evaluation window is
measured consistently from one source.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from mclab.config import path

SESSION_MINUTES = 390


def load_bars(symbol: str) -> pd.DataFrame:
    """Cleaned regular-session 1-minute bars for ``symbol`` (Phase 0 output)."""
    b = pd.read_parquet(path("data_processed") / "bars_1min" / f"symbol={symbol}.parquet",
                        columns=["session", "minute", "open", "close"])
    b["session"] = pd.to_datetime(b["session"]).astype("datetime64[ns]")
    return b.sort_values(["session", "minute"]).reset_index(drop=True)


def five_minute_returns(bars: pd.DataFrame) -> pd.DataFrame:
    """Per-session 5-minute log returns: rows = sessions, column k = return over minutes [5k, 5k+5)."""
    out = {}
    for sess, g in bars.groupby("session", sort=True):
        n = len(g) // 5
        if n == 0:
            continue
        close = g["close"].to_numpy()
        p = np.concatenate([[g["open"].iloc[0]], close[4: 5 * n: 5]])
        out[sess] = np.diff(np.log(p))
    width = max(len(v) for v in out.values())
    arr = np.full((len(out), width), np.nan)
    for i, v in enumerate(out.values()):
        arr[i, : len(v)] = v
    return pd.DataFrame(arr, index=pd.DatetimeIndex(list(out), name="date"))


def rv_from_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Daily 5-minute realized variance and the number of 5-minute returns."""
    r5 = five_minute_returns(bars)
    return pd.DataFrame({"rv": (r5**2).sum(axis=1, min_count=1), "n_bars": r5.notna().sum(axis=1)})


def _taq_rv(symbol: str) -> pd.Series:
    """Imported TAQ realized variance, or an empty series (fresh servers and newly added tickers have none)."""
    f = path("data_raw") / "existing" / "rv_5min_taq.parquet"
    if not f.exists():
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="date"), name="rv")
    taq = pd.read_parquet(f)
    return taq[taq["symbol"] == symbol].set_index("date")["rv"].astype(float)


@lru_cache(maxsize=16)
def daily_panel(symbol: str) -> pd.DataFrame:
    """One row per trading day: close, log returns (close-close, open-close, overnight), rv, vix2.

    ``rv`` is in daily variance units of open-to-close returns; ``vix2`` is
    ``(VIX/100)^2 / 252`` (30-day implied daily variance of the S&P 500), lagged
    to the same close. ``rv_source`` says where each RV value came from.
    """
    d = pd.read_parquet(path("data_processed") / "daily.parquet")
    d = d[d["symbol"] == symbol].set_index("date").sort_index()
    p = pd.DataFrame(index=d.index)
    p["close"] = d["close"]
    p["open"] = d["open"]
    p["r_cc"] = np.log(d["close"]).diff()
    p["r_oc"] = np.log(d["close"] / d["open"])
    p["r_on"] = np.log(d["open"] / d["close"].shift(1))

    own = rv_from_bars(load_bars(symbol))["rv"]
    rv = _taq_rv(symbol)
    rv = rv[rv.index < own.index.min()]
    p["rv"] = (pd.concat([rv, own]) if len(rv) else own).reindex(p.index)
    p["rv_source"] = np.where(p.index >= own.index.min(), "alpaca_5min", "taq_5min")
    p.loc[p["rv"].isna(), "rv_source"] = None

    vix = pd.read_parquet(path("data_processed") / "vix.parquet").set_index("date")["vix"]
    p["vix2"] = (vix.reindex(p.index).ffill() / 100.0) ** 2 / 252.0
    return p.dropna(subset=["r_cc"])


def rv_overlap(symbol: str) -> pd.DataFrame:
    """TAQ and Alpaca 5-minute RV on the days both exist (a data consistency check)."""
    taq = _taq_rv(symbol)
    own = rv_from_bars(load_bars(symbol))["rv"]
    both = pd.concat({"taq": taq, "alpaca": own}, axis=1).dropna()
    return both
