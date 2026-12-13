"""Read-only check of the Alpaca market-data keys (``make check-keys``).

Requests the latest SPY bar from Alpaca's *market-data* API and reports
"keys OK" or the exact error. It never calls a trading or order endpoint and
never prints the key values.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

DATA_URL = "https://data.alpaca.markets/v2/stocks/SPY/bars/latest?feed=iex"


def load_env(path: Path) -> None:
    """Load KEY=VALUE lines from a .env file into os.environ (no overrides)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> int:
    load_env(Path(__file__).resolve().parents[1] / ".env")
    key = os.environ.get("ALPACA_API_KEY", "")
    secret = os.environ.get("ALPACA_SECRET_KEY", "")
    if not key or not secret:
        print("keys missing: set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env")
        return 1
    req = urllib.request.Request(
        DATA_URL,
        headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        print(f"keys FAILED: HTTP {exc.code} {exc.reason}: {detail}")
        return 1
    except urllib.error.URLError as exc:
        print(f"keys check could not reach Alpaca: {exc.reason}")
        return 1
    bar = body.get("bar", {})
    print(f"keys OK: latest SPY bar t={bar.get('t')} close={bar.get('c')} (IEX feed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
