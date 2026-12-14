"""Websocket hub: workers (threads) publish JSON messages; each client gets those for its subscriptions."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket


@dataclass(eq=False)
class Client:
    ws: WebSocket
    tickers: set[str] = field(default_factory=set)
    sessions: set[str] = field(default_factory=set)
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=500))

    def wants(self, msg: dict[str, Any]) -> bool:
        if msg.get("type") in ("status", "replay"):
            return True
        if msg.get("session_id"):
            return msg["session_id"] in self.sessions
        return msg.get("ticker") in self.tickers


class Hub:
    def __init__(self) -> None:
        self.clients: set[Client] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    def subscribed_tickers(self) -> set[str]:
        return set().union(*(c.tickers for c in self.clients)) if self.clients else set()

    def subscribed_sessions(self) -> set[str]:
        return set().union(*(c.sessions for c in self.clients)) if self.clients else set()

    def publish(self, msg: dict[str, Any]) -> None:
        """Thread-safe: queue ``msg`` for every interested client (oldest dropped when a client lags)."""
        if self.loop is None or not self.clients:
            return
        data = json.dumps(msg, default=float)

        def put() -> None:
            for c in list(self.clients):
                if c.wants(msg):
                    if c.queue.full():
                        c.queue.get_nowait()
                    c.queue.put_nowait(data)

        self.loop.call_soon_threadsafe(put)
