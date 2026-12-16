"""Operator alerts: always logged, and posted to ``MCLAB_ALERT_URL`` (Slack, Discord or ntfy) when it is set."""

from __future__ import annotations

import logging
import os
import threading
import time
from urllib.parse import urlparse

log = logging.getLogger("mclab.alerts")
REPEAT_S = 6 * 3600  # the same alert at most every 6 hours
_sent: dict[str, float] = {}
_lock = threading.Lock()


def alert(text: str, key: str | None = None) -> bool:
    """Returns whether the alert went out (False when it repeats a recent one)."""
    key = key or text
    with _lock:
        if time.monotonic() - _sent.get(key, -1e9) < REPEAT_S:
            return False
        _sent[key] = time.monotonic()
    log.error("ALERT %s", text)
    url = os.environ.get("MCLAB_ALERT_URL")
    if url:
        threading.Thread(target=_post, args=(url, f"MonteCarlo Lab: {text}"[:1500]), daemon=True).start()
    return True


def clear(key: str) -> None:
    """Forget an alert whose cause is gone, so that it can fire again."""
    with _lock:
        _sent.pop(key, None)


def _post(url: str, text: str) -> None:
    import requests

    try:
        if "ntfy" in (urlparse(url).hostname or ""):
            requests.post(url, data=text.encode(), timeout=10).raise_for_status()
        else:  # Slack reads "text", Discord reads "content"
            requests.post(url, json={"text": text, "content": text}, timeout=10).raise_for_status()
    except Exception as e:
        log.warning("alert could not be delivered: %s", type(e).__name__)  # never log the URL: it is a secret
