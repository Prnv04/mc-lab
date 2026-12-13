"""Rate limiting and retry helpers shared by the data sources."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import TypeVar

log = logging.getLogger(__name__)
T = TypeVar("T")


class RateLimiter:
    """Allow at most ``max_calls`` per ``period`` seconds (sliding window)."""

    def __init__(self, max_calls: int, period: float = 60.0) -> None:
        self.max_calls = max_calls
        self.period = period
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            while self._calls and now - self._calls[0] >= self.period:
                self._calls.popleft()
            if len(self._calls) >= self.max_calls:
                sleep = self.period - (now - self._calls[0])
                time.sleep(max(sleep, 0.0))
                self._calls.popleft()
            self._calls.append(time.monotonic())


def retry(fn: Callable[[], T], what: str, tries: int = 5, base: float = 2.0,
          retry_on: tuple[type[BaseException], ...] = (Exception,)) -> T:
    """Call ``fn`` with exponential backoff (2, 4, 8, ... seconds)."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except retry_on as exc:
            if attempt == tries:
                raise
            delay = base ** attempt
            log.warning("%s failed (%s); retry %d/%d in %.0fs", what, exc, attempt, tries - 1, delay)
            time.sleep(delay)
    raise RuntimeError("unreachable")
