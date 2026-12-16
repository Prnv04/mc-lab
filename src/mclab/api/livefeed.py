"""Alpaca market-data websocket (IEX): trades and 1-minute bars for the active symbols, with reconnects.

Market data only: the host is the data stream, never a trading endpoint. The free plan
allows one connection and 30 symbols. While the stream is down the ingest worker polls
the REST bars instead, so a dropped connection costs freshness, not the session.
"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from collections.abc import Callable
from typing import Any

import pandas as pd

from mclab.api import nyse
from mclab.data.sources.alpaca import from_alpaca, to_alpaca

log = logging.getLogger(__name__)
URL = "wss://stream.data.alpaca.markets/v2/iex"
MAX_BACKOFF_S = 60.0
FATAL_CODES = {401, 402, 403, 404, 409}  # bad or missing keys, or no access to the feed: retry slowly


class FeedError(RuntimeError):
    def __init__(self, code: int, msg: str) -> None:
        super().__init__(f"{msg} (code {code})")
        self.code = code


def backoff(attempt: int) -> float:
    """1, 2, 4, ... seconds up to a minute, with jitter so that clients do not reconnect in step."""
    return min(2.0 ** attempt, MAX_BACKOFF_S) * random.uniform(0.75, 1.25)


class LiveFeed:
    """Background thread that keeps one stream open while the market is open."""

    def __init__(self, market: Any, symbols: Callable[[], list[str]], connect: Callable[..., Any] | None = None,
                 is_open: Callable[[], bool] = nyse.is_open, sleep: Callable[[float], Any] | None = None) -> None:
        self.market, self.symbols, self.is_open = market, symbols, is_open
        self._connect = connect
        self._stop = threading.Event()
        self._sleep = sleep or self._stop.wait
        self.connected = False
        self.reconnects = 0
        self.last_error: str | None = None
        self.on_connect: Callable[[], None] | None = None  # fills the gap left by an outage
        self.thread = threading.Thread(target=self.run, name="livefeed", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict[str, Any]:
        return {"connected": self.connected, "reconnects": self.reconnects, "last_error": self.last_error}

    # ---------------------------------------------------------------- loop
    def run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            if not self.is_open() or not self.symbols():
                self._sleep(2.0)
                continue
            t0 = time.monotonic()
            try:
                self._session()
            except FeedError as e:
                self.last_error = str(e)
                attempt = 6 if e.code in FATAL_CODES or e.code == 406 else attempt
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"[:200]
            was_up, self.connected = self.connected, False
            if self._stop.is_set() or not self.is_open():
                continue
            if was_up and time.monotonic() - t0 > 60:
                attempt = 0
            self.reconnects += 1
            wait = backoff(attempt)
            log.warning("live stream down (%s); reconnecting in %.0fs", self.last_error, wait)
            attempt += 1
            self._sleep(wait)

    def _session(self) -> None:
        connect = self._connect
        if connect is None:
            from websockets.sync.client import connect
        with connect(URL, open_timeout=10, close_timeout=3) as ws:
            self._expect(ws, "connected")
            ws.send(json.dumps({"action": "auth", "key": os.environ.get("ALPACA_API_KEY", ""),
                                "secret": os.environ.get("ALPACA_SECRET_KEY", "")}))
            self._expect(ws, "authenticated")
            self.connected, self.last_error = True, None
            have: set[str] = set()
            if self.on_connect:
                self.on_connect()
            while not self._stop.is_set() and self.is_open():
                want = set(self.symbols())
                for action, syms in (("subscribe", want - have), ("unsubscribe", have - want)):
                    if syms:
                        s = sorted(to_alpaca(x) for x in syms)
                        ws.send(json.dumps({"action": action, "trades": s, "bars": s}))
                have = want
                try:
                    raw = ws.recv(timeout=1.0)
                except TimeoutError:
                    continue
                for m in json.loads(raw):
                    self.handle(m)

    @staticmethod
    def _expect(ws: Any, what: str) -> None:
        for m in json.loads(ws.recv(timeout=10)):
            if m.get("T") == "error":
                raise FeedError(int(m.get("code", 0)), str(m.get("msg", "error")))
            if m.get("T") == "success" and m.get("msg") == what:
                return
        raise FeedError(0, f"no '{what}' message from the stream")

    def handle(self, m: dict[str, Any]) -> None:
        kind = m.get("T")
        if kind == "t":
            self.market.add_trade(from_alpaca(m["S"]), float(m["p"]), pd.Timestamp(m["t"]))
        elif kind in ("b", "u"):  # minute bar, or a corrected one
            self.market.add_bar(from_alpaca(m["S"]), pd.Timestamp(m["t"]), float(m["o"]), float(m["h"]), float(m["l"]),
                                float(m["c"]), float(m["v"]))
        elif kind == "error":
            raise FeedError(int(m.get("code", 0)), str(m.get("msg", "error")))
