"""Data refresh for the live app: nightly recalibration inputs, catch-up after downtime, new tickers on demand.

``python -m mclab.workers.refresh [--symbols A,B] [--bootstrap]``

Everything goes to the data folder in use (``MCLAB_DATA_DIR`` for the live app), so the
experiments' data never changes. The API runs this in a separate process: pandas work on
millions of rows must not slow the advisor, and its memory is returned when it ends.
Model fits need no stored state: they are refitted from these files for each new session.
"""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import pandas as pd

from mclab.api import nyse
from mclab.config import ROOT, data_override, load_config, path, universe

log = logging.getLogger("mclab.refresh")
KEEP_BACKUPS = 14


def stored_symbols() -> list[str]:
    """Development tickers plus every ticker someone has added."""
    have = {p.stem.split("=")[1] for p in (path("data_processed") / "bars_1min").glob("symbol=*.parquet")}
    return sorted(set(universe("dev")) | have)


def has_history(ticker: str) -> bool:
    return (path("data_processed") / "bars_1min" / f"symbol={ticker}.parquet").exists()


def last_stored_session() -> pd.Timestamp | None:
    f = path("data_processed") / "bars_1min" / f"symbol={universe('dev')[0]}.parquet"
    if not f.exists():
        return None
    return pd.Timestamp(pd.read_parquet(f, columns=["session"])["session"].max())


def seed_from_experiments() -> None:
    """First run of a separate live folder on the development machine: start from a copy of the stored data."""
    base = data_override()
    src = ROOT / "data"
    if base is None or base == src or path("data_raw").exists() or not (src / "raw").exists():
        return
    log.info("seeding %s from the stored data", base)
    for part in ("raw", "processed"):
        if (src / part).exists():
            shutil.copytree(src / part, base / part)


def refresh_symbols(symbols: list[str]) -> list[str]:
    """Daily and 1-minute history up to the last completed session, cleaned. Returns the symbols that failed."""
    from mclab.data import clean
    from mclab.data import download as dl
    from mclab.data.sources import alpaca

    cfg = load_config()["data"]
    failed = []
    for s in symbols:
        try:
            dl.download_daily([s], cfg["daily_start"], None, scratch=False)
        except Exception:
            log.exception("daily %s failed", s)
            failed.append(s)
    raw = path("data_raw") / "yfinance" / "daily"
    with_daily = sorted(p.parent.name.split("=")[1] for p in raw.glob("symbol=*/data.parquet"))
    daily = clean.write_daily(with_daily)
    for s in symbols:
        try:
            dl.download_intraday([s], scratch=False)
            done = clean.clean_symbol(s, daily, cfg["reconcile_tolerance"])
            if done is None:
                raise RuntimeError("no 1-minute bars")
            rep = done[1]
            # a split or dividend re-scales the adjusted history: most old sessions stop matching, so refetch it all
            if rep["reconcile_mismatches"] > 0.5 * max(rep["sessions_reconciled"], 1) and alpaca.keys_available():
                log.info("%s: stored 1-minute history no longer matches the daily closes; refetching", s)
                shutil.rmtree(path("data_raw") / "alpaca" / "bars_1min" / f"symbol={s}", ignore_errors=True)
                dl.download_intraday([s], scratch=True)
                clean.clean_symbol(s, daily, cfg["reconcile_tolerance"])
        except Exception:
            log.exception("intraday %s failed", s)
            failed.append(s)
    return sorted(set(failed))


def fill_outcomes() -> int:
    """Close prices for live advice whose session ended while the server was down."""
    from mclab.api.db import DB

    f = db_file()
    if not f.exists():
        return 0
    db, n = DB(f), 0
    for row in db.open_outcomes(str(nyse.ny_now().date())):
        b = path("data_processed") / "bars_1min" / f"symbol={row['ticker']}.parquet"
        if b.exists():
            d = pd.read_parquet(b, columns=["session", "minute", "close"])
            d = d[pd.to_datetime(d["session"]) == pd.Timestamp(row["session"])]
            if len(d):
                n += db.set_outcome(row["session_id"], float(d.sort_values("minute")["close"].iloc[-1]))
    return n


def db_file():
    return path("data_cache") / "api.sqlite" if not os.environ.get("MCLAB_DB") else ROOT / os.environ["MCLAB_DB"]


def backup() -> str | None:
    """A consistent copy of the app database (accounts, holdings, advice log); the last 14 are kept."""
    src = db_file()
    if not src.exists():
        return None
    out = path("data_cache") / "backups"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"api-{nyse.ny_now().strftime('%Y%m%d-%H%M%S')}.sqlite"
    a, b = sqlite3.connect(src), sqlite3.connect(dst)
    try:
        a.backup(b)
        ok = b.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        a.close()
        b.close()
    if ok != "ok":
        dst.unlink()
        raise RuntimeError(f"backup failed its integrity check: {ok}")
    for old in sorted(out.glob("api-*.sqlite"))[:-KEEP_BACKUPS]:
        old.unlink()
    return dst.name


def run(symbols: list[str] | None = None, reason: str = "manual") -> dict[str, Any]:
    from mclab.data import download as dl

    t0 = time.time()
    steps: dict[str, Any] = {}
    errors: list[str] = []

    def step(name: str, fn: Callable[[], Any]) -> None:
        t = time.time()
        try:
            out = fn()
            steps[name] = {"seconds": round(time.time() - t, 1), "result": out}
            if name == "symbols" and out:
                errors.append(f"symbols failed: {', '.join(out)}")
        except Exception as e:
            log.exception("step %s failed", name)
            errors.append(f"{name}: {type(e).__name__}: {e}"[:300])

    start = load_config()["data"]["daily_start"]
    seed_from_experiments()
    if symbols is None:
        step("backup", backup)
        step("vix", lambda: dl.download_vix(start, None, False))
        step("rates", lambda: dl.download_rates(start, None, False))
    step("symbols", lambda: refresh_symbols(symbols or stored_symbols()))
    step("options", lambda: dl.download_options(symbols or universe("dev")))
    if symbols is None:
        step("outcomes", fill_outcomes)
        for idx in ("sp100", "sp500"):
            step(f"market {idx}", lambda i=idx: dl.download_market_daily(i))
    last = last_stored_session()
    rep = {"reason": reason, "symbols": symbols, "finished": nyse.ny_now().isoformat(), "ok": not errors, "errors": errors,
           "seconds": round(time.time() - t0, 1), "last_session": None if last is None else str(last.date()), "steps": steps}
    if symbols is None:
        f = path("data_cache") / "refresh.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rep, indent=2, default=str) + "\n")
    return rep


class Refresher:
    """Runs refreshes one at a time in a child process and tells the API when new data is in place."""

    def __init__(self, on_done: Callable[[], None], alert: Callable[[str], None]) -> None:
        self.on_done, self.alert = on_done, alert
        self.lock = threading.Lock()
        self.running: str | None = None
        self._behind = (-1e9, 0)
        self.last_start = -1e9  # time.monotonic() of the last full refresh
        self.preparing: dict[str, str] = {}  # ticker -> "preparing" or an error message

    def behind(self) -> int:
        """Completed sessions missing from the stored history."""
        last = last_stored_session()
        if last is None:
            return 999
        cur = nyse.current()
        n = nyse.sessions_between(last, cur.date)
        if last < cur.date and nyse.ny_now() > cur.close + pd.Timedelta(hours=2, minutes=30):
            n += 1
        return n

    def behind_cached(self) -> int:
        """``behind`` at most once a minute: the status route is polled by every open page."""
        if time.monotonic() - self._behind[0] > 60:
            self._behind = (time.monotonic(), self.behind())
        return self._behind[1]

    def _child(self, args: list[str], timeout: int) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "mclab.workers.refresh", *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=timeout, check=False)

    def run(self, reason: str) -> bool:
        with self.lock:
            self.running, self.last_start = reason, time.monotonic()
            try:
                r = self._child(["--reason", reason], 3 * 3600)
                if r.returncode:
                    self.alert(f"data refresh ({reason}) had errors: {(r.stdout or r.stderr).strip()[-400:]}")
                self.on_done()
                self._behind = (-1e9, 0)
                return r.returncode == 0
            except Exception as e:
                self.alert(f"data refresh ({reason}) failed: {type(e).__name__}: {e}")
                return False
            finally:
                self.running = None

    def prepare(self, ticker: str) -> None:
        """Fetch a new ticker in the background (about half a minute)."""
        if self.preparing.get(ticker) == "preparing":
            return
        self.preparing[ticker] = "preparing"

        def work() -> None:
            with self.lock:
                try:
                    r = self._child(["--symbols", ticker, "--reason", "on demand"], 900)
                    ok = (path("data_processed") / "bars_1min" / f"symbol={ticker}.parquet").exists()
                    self.on_done()
                    if ok:
                        self.preparing.pop(ticker, None)
                    else:
                        log.warning("prepare %s failed: %s", ticker, r.stderr[-400:])
                        self.preparing[ticker] = f"could not load data for {ticker}; try again later"
                except Exception as e:
                    log.warning("prepare %s failed: %s", ticker, e)
                    self.preparing[ticker] = f"could not load data for {ticker}; try again later"

        threading.Thread(target=work, name=f"prepare-{ticker}", daemon=True).start()

    def status(self) -> dict[str, Any]:
        f = path("data_cache") / "refresh.json"
        last = json.loads(f.read_text()) if f.exists() else None
        return {"running": self.running, "behind": self.behind(),
                "last": None if last is None else {k: last[k] for k in ("finished", "ok", "errors", "last_session", "seconds")}}


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", default=None, help="only these tickers (comma separated)")
    ap.add_argument("--reason", default="manual")
    a = ap.parse_args(argv)
    load_dotenv(ROOT / ".env")
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.handlers.RotatingFileHandler(logs / "refresh.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"),
        logging.StreamHandler()])
    rep = run(a.symbols.split(",") if a.symbols else None, a.reason)
    print(json.dumps({k: rep[k] for k in ("ok", "errors", "seconds", "last_session")}))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
