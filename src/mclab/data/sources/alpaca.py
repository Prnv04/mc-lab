"""Alpaca historical bars (market-data API only).

Uses ``https://data.alpaca.markets/v2/stocks/bars``. This module never calls a
trading, account or order endpoint, and never logs the keys.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator

import pandas as pd
import requests

from mclab.data.sources._net import RateLimiter, retry

log = logging.getLogger(__name__)
BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
_ALLOWED_HOST = "data.alpaca.markets"


class AlpacaKeyError(RuntimeError):
    """Keys missing or rejected."""


def keys_available() -> bool:
    return bool(os.environ.get("ALPACA_API_KEY")) and bool(os.environ.get("ALPACA_SECRET_KEY"))


class AlpacaBars:
    """Paged, rate-limited download of historical bars for one symbol."""

    def __init__(self, max_calls_per_min: int = 180, feed: str = "sip",
                 adjustment: str = "all", page_limit: int = 10000) -> None:
        if not keys_available():
            raise AlpacaKeyError("ALPACA_API_KEY / ALPACA_SECRET_KEY not set")
        self.session = requests.Session()
        self.session.headers.update({
            "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
            "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"],
        })
        self.limiter = RateLimiter(max_calls_per_min, 60.0)
        self.feed, self.adjustment, self.page_limit = feed, adjustment, page_limit

    def _get(self, params: dict[str, str]) -> dict:
        assert BARS_URL.split("/")[2] == _ALLOWED_HOST  # market data only

        def call() -> dict:
            self.limiter.wait()
            resp = self.session.get(BARS_URL, params=params, timeout=60)
            if resp.status_code in (401, 403):
                raise AlpacaKeyError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            if resp.status_code == 429 or resp.status_code >= 500:
                raise requests.HTTPError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            return resp.json()

        return retry(call, f"alpaca bars {params.get('symbols')}",
                     retry_on=(requests.RequestException,))

    def pages(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp,
              timeframe: str = "1Min") -> Iterator[pd.DataFrame]:
        """Yield one DataFrame per page of bars in [start, end)."""
        params = {
            "symbols": symbol, "timeframe": timeframe,
            "start": start.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": end.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": str(self.page_limit), "adjustment": self.adjustment,
            "feed": self.feed, "sort": "asc",
        }
        while True:
            body = self._get(params)
            bars = (body.get("bars") or {}).get(symbol) or []
            if bars:
                yield to_frame(bars, symbol)
            token = body.get("next_page_token")
            if not token:
                return
            params["page_token"] = token


def to_frame(bars: list[dict], symbol: str) -> pd.DataFrame:
    """Alpaca bar dicts -> tidy frame with a UTC ``timestamp``."""
    df = pd.DataFrame(bars).rename(columns={
        "t": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close",
        "v": "volume", "n": "trades", "vw": "vwap",
    })
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df.insert(0, "symbol", symbol)
    cols = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "trades", "vwap"]
    return df[[c for c in cols if c in df.columns]]
