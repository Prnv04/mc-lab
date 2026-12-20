"""Data download CLI (``make data``).

Fills the gaps left after importing the owner's existing data and can rebuild
everything from scratch::

    python -m mclab.data.download --universe dev \
        --what daily,intraday,vix,rates,options,earnings,constituents \
        --start 2011-01-01 [--end YYYY-MM-DD] [--interval 1Min] [--from-scratch]

Re-running only fetches missing ranges. Intraday uses Alpaca when keys exist,
otherwise yfinance 1-minute (~30 days) and 5-minute (60 days) bars, flagged as
short history in the log and the manifest.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm

from mclab.config import ROOT, load_config, path, universe
from mclab.data import manifest
from mclab.data.sources import alpaca, fred, treasury, wikipedia
from mclab.data.sources import yfinance_src as yfs
from mclab.data.store import (
    intraday_span,
    merge_write,
    read_intraday,
    validate_bars,
    write_intraday,
)

log = logging.getLogger("mclab.download")
ALL = ["daily", "intraday", "vix", "rates", "options", "earnings", "constituents"]
DAILY_KEYS = ["symbol", "date"]


def _existing(name: str) -> pd.DataFrame | None:
    f = path("data_raw") / "existing" / f"{name}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def _src(source: str, scratch: bool, seed: str = "") -> str:
    seed_txt = f"{seed} data " if seed else ""
    return source if scratch else f"{source} (+ {seed_txt}seeded from owner_volatility_project)"


def _today() -> pd.Timestamp:
    return pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()


# ----------------------------------------------------------------------------- daily
def download_daily(symbols: list[str], start: str, end: str | None, scratch: bool) -> None:
    raw = path("data_raw")
    for sym in tqdm(symbols, desc="daily"):
        f = raw / "yfinance" / "daily" / f"symbol={sym}" / "data.parquet"
        cur = None if scratch else (pd.read_parquet(f) if f.exists() else None)
        if cur is None and not scratch:
            ex = _existing("daily_ohlcv")
            if ex is not None and sym in set(ex["symbol"]):
                cur = ex[(ex["symbol"] == sym) & (ex["date"] >= pd.Timestamp(start))].assign(
                    source="owner_volatility_project")
                log.info("daily %s: seeded %d rows from the existing data", sym, len(cur))
        if cur is None or cur.empty:
            new = yfs.daily(sym, start, end).assign(source="yfinance")
            out = validate_bars(new, "date", f"daily {sym}")
        else:
            last = cur["date"].max()
            overlap_from = (last - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
            new = yfs.daily(sym, overlap_from, end).assign(source="yfinance")
            both = cur.merge(new, on="date", suffixes=("_old", "_new"))
            drift = (both["close_new"] / both["close_old"] - 1).abs().max() if len(both) else 0.0
            if drift > 1e-3:
                # A new dividend or split re-scaled Yahoo's adjusted history: refetch in full.
                log.info("daily %s: adjusted history changed (max diff %.4f); refetching", sym, drift)
                out = validate_bars(yfs.daily(sym, start, end).assign(source="yfinance"), "date", f"daily {sym}")
            else:
                add = new[new["date"] > last]
                out = validate_bars(pd.concat([cur, add], ignore_index=True), "date", f"daily {sym}")
                log.info("daily %s: +%d new rows", sym, len(add))
        f.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(f, index=False)
    full = pd.concat([pd.read_parquet(raw / "yfinance" / "daily" / f"symbol={s}" / "data.parquet") for s in symbols])
    manifest.record("daily_ohlcv", full, raw / "yfinance" / "daily", _src("yfinance", scratch),
                    adjusted="split and dividend adjusted (auto_adjust=True)")


def download_market_daily(index: str = "sp100", start: str = "2024-06-01", end: str | None = None) -> None:
    """Daily bars of a whole index for the Market page, in one file apart from the experiments' daily data.

    ``download_daily`` is not used here on purpose: with a late ``start`` it could refetch, and so shorten, the
    long history of the development tickers that every experiment depends on.
    """
    f = path("data_raw") / "yfinance" / "daily_market" / f"{index}.parquet"
    frames, failed = [], []
    for sym in tqdm(universe(index), desc=f"daily {index}"):
        try:
            df = yfs.daily(sym, start, end)
        except Exception as exc:  # one bad symbol must not lose the other 100
            log.warning("market daily %s failed: %s", sym, exc)
            df = pd.DataFrame()
        if df.empty:
            failed.append(sym)
            continue
        frames.append(validate_bars(df.assign(source="yfinance"), "date", f"daily {sym}"))
    if not frames:
        raise RuntimeError(f"no daily bars downloaded for {index}")
    full = pd.concat(frames, ignore_index=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(f, index=False)
    manifest.record(f"daily_market_{index}", full, f, "yfinance", missing=failed,
                    adjusted="split and dividend adjusted (auto_adjust=True)")
    log.info("market daily %s: %d symbols, missing %s", index, len(frames), failed)


# -------------------------------------------------------------------------- intraday
def _alpaca_intraday(symbols: list[str], end: pd.Timestamp, scratch: bool) -> None:
    cfg = load_config()["data"]
    ap = cfg["alpaca"]
    client = alpaca.AlpacaBars(ap["max_calls_per_min"], ap["feed"], ap["adjustment"], ap["page_limit"])
    raw = path("data_raw")
    want_start = (end - pd.DateOffset(years=cfg["intraday_years"])).normalize()
    for sym in symbols:
        span = None if scratch else intraday_span(raw, "alpaca", "bars_1min", sym)
        ranges: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        if span is None:
            ranges.append((want_start, end))
        else:
            if span[0] > want_start + pd.Timedelta(days=1):
                ranges.append((want_start, span[0]))
            if span[1] < end - pd.Timedelta(minutes=2):
                ranges.append((span[1] + pd.Timedelta(minutes=1), end))
        if not ranges:
            log.info("intraday %s: up to date", sym)
            continue
        for a, b in ranges:
            months = list(pd.date_range(a.normalize(), b, freq="MS", tz="UTC")) or []
            edges = [a] + [m for m in months if a < m < b] + [b]
            n = 0
            for s, e in tqdm(list(zip(edges[:-1], edges[1:], strict=True)), desc=f"1min {sym}"):
                chunk = [p for p in client.pages(sym, s, e)]
                if chunk:
                    df = validate_bars(pd.concat(chunk, ignore_index=True), "timestamp", f"1min {sym}")
                    write_intraday(raw, "alpaca", "bars_1min", df)  # per month: resumable
                    n += len(df)
            log.info("intraday %s: +%d bars for %s..%s", sym, n, a, b)
    frames = {s: read_intraday(raw, "alpaca", "bars_1min", s) for s in symbols}
    full = pd.concat(frames.values(), ignore_index=True)
    manifest.record("bars_1min", full, raw / "alpaca" / "bars_1min", "alpaca",
                    feed=ap["feed"], adjustment=ap["adjustment"], short_history=False,
                    note="includes extended hours; mclab.data.clean keeps 09:30-16:00 ET")


def _yf_intraday(symbols: list[str]) -> None:
    raw = path("data_raw")
    log.warning("NO ALPACA KEYS: intraday falls back to yfinance (1-minute ~30 days, 5-minute 60 days). "
                "History is SHORT; results using intraday data are limited.")
    for interval, dataset, period in (("1m", "bars_1min", "30d"), ("5m", "bars_5min", "60d")):
        for sym in tqdm(symbols, desc=f"yf {interval}"):
            df = validate_bars(yfs.intraday(sym, interval, period), "timestamp", f"yf {interval} {sym}")
            write_intraday(raw, "yfinance", dataset, df)
        full = pd.concat([read_intraday(raw, "yfinance", dataset, s) for s in symbols], ignore_index=True)
        manifest.record(f"{dataset}_yfinance", full, raw / "yfinance" / dataset, "yfinance", short_history=True,
                        warning="fallback without Alpaca keys: short intraday history")


def download_intraday(symbols: list[str], scratch: bool) -> None:
    delay = load_config()["data"]["alpaca"]["end_delay_minutes"]
    end = pd.Timestamp.now(tz="UTC").floor("min") - pd.Timedelta(minutes=delay)
    if alpaca.keys_available():
        try:
            _alpaca_intraday(symbols, end, scratch)
            return
        except alpaca.AlpacaKeyError as exc:
            log.error("Alpaca rejected the keys (%s); using the yfinance fallback", exc)
    _yf_intraday(symbols)


# ------------------------------------------------------------------- vix / rates
def download_vix(start: str, end: str | None, scratch: bool) -> None:
    f = path("data_raw") / "yfinance" / "vix" / "data.parquet"
    cur = None if scratch else (pd.read_parquet(f) if f.exists() else _existing("vix_family"))
    since = start if cur is None else (cur["date"].max() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    new = yfs.vix_family(since, end)
    df = new if cur is None else pd.concat([cur, new], ignore_index=True)
    df = df.drop_duplicates("date", keep="last")
    df = df[df["date"] >= pd.Timestamp(start)] if scratch else df
    out = merge_write(f, df, ["date"]) if not scratch else _overwrite(f, df, ["date"])
    manifest.record("vix_family", out, f, _src("yfinance", scratch),
                    columns=[c for c in out.columns if c != "date"])


def download_rates(start: str, end: str | None, scratch: bool) -> None:
    sid = load_config()["data"]["fred_series"]
    f = path("data_raw") / "fred" / sid / "data.parquet"
    cur = None if scratch else (pd.read_parquet(f) if f.exists() else _existing("rates_dgs3mo"))
    since = start if cur is None else (cur["date"].max() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    src = "FRED CSV"
    try:
        new = fred.series(sid, since, end)
    except requests.RequestException as e:
        if sid != "DGS3MO":
            raise
        log.warning("FRED failed (%s); using the US Treasury's own file", type(e).__name__)
        new, src = treasury.rate_3m(since, end), "US Treasury CSV"
    df = new if cur is None else pd.concat([cur, new], ignore_index=True)
    out = _overwrite(f, df.drop_duplicates("date", keep="last"), ["date"])
    manifest.record(f"rates_{sid.lower()}", out, f, _src(src, scratch), units="percent")


def _overwrite(f: Path, df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    f.parent.mkdir(parents=True, exist_ok=True)
    df = df.sort_values(keys).reset_index(drop=True)
    df.to_parquet(f, index=False)
    return df


# ---------------------------------------------------------- options / earnings
def download_options(symbols: list[str]) -> None:
    raw = path("data_raw")
    day = _today().strftime("%Y-%m-%d")
    for sym in tqdm(symbols, desc="options"):
        f = raw / "yfinance" / "options" / f"symbol={sym}" / f"snapshot={day}.parquet"
        if f.exists():
            continue
        df = yfs.option_chains(sym)
        if df.empty:
            log.warning("options %s: no chain returned", sym)
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(f, index=False)
        log.info("options %s: %d contracts", sym, len(df))
    snaps = sorted((raw / "yfinance" / "options").glob(f"symbol=*/snapshot={day}.parquet"))
    if snaps:
        full = pd.concat([pd.read_parquet(s) for s in snaps], ignore_index=True)
        manifest.record(f"options_snapshot_{day}", full, raw / "yfinance" / "options", "yfinance",
                        note="delayed quotes; one snapshot per day builds history over time")


def download_earnings(symbols: list[str], scratch: bool) -> None:
    f = path("data_raw") / "earnings" / "data.parquet"
    base = None if scratch else (pd.read_parquet(f) if f.exists() else _existing("earnings_dates"))
    frames = [] if base is None else [base]
    for sym in tqdm([s for s in symbols if s != "SPY"], desc="earnings"):
        frames.append(yfs.earnings_dates(sym, limit=60).assign(source="yfinance"))
    df = pd.concat(frames, ignore_index=True)[["symbol", "date", "before_open", "source"]]
    out = _overwrite(f, df.drop_duplicates(["symbol", "date"], keep="first"), ["symbol", "date"])
    manifest.record("earnings_dates", out, f, _src("yfinance", scratch, "IBES/Compustat"))


def download_constituents() -> None:
    udir = path("universe_dir")
    day = _today().strftime("%Y-%m-%d")
    for idx in ("sp100", "sp500"):
        if list(udir.glob(f"{idx}_*.csv")) and (udir / f"{idx}_{day}.csv").exists():
            continue
        try:
            df = wikipedia.constituents(idx)
        except Exception as exc:
            log.error("constituents %s failed (%s); keeping the last committed snapshot", idx, exc)
            continue
        udir.mkdir(parents=True, exist_ok=True)
        df.to_csv(udir / f"{idx}_{day}.csv", index=False)
        manifest.record(f"constituents_{idx}", df, udir / f"{idx}_{day}.csv", "wikipedia",
                        count=len(df), snapshot=day)


# ------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", default="dev")
    ap.add_argument("--what", default=",".join(ALL))
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--interval", default="1Min")
    ap.add_argument("--from-scratch", action="store_true")
    ap.add_argument("--market-daily", metavar="INDEX", default=None,
                    help="only download daily bars of a whole index (sp100, sp500) for the Market page")
    args = ap.parse_args(argv)

    load_dotenv(ROOT / ".env")
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "logs" / "download.log"), logging.StreamHandler()])
    if args.interval != "1Min":
        raise SystemExit("only --interval 1Min is supported")
    if args.market_daily:
        download_market_daily(args.market_daily, args.start or "2024-06-01", args.end)
        return
    cfg = load_config()
    start = args.start or cfg["data"]["daily_start"]
    symbols = universe(args.universe)
    what = [w.strip() for w in args.what.split(",") if w.strip()]
    unknown = set(what) - set(ALL)
    if unknown:
        raise SystemExit(f"unknown --what: {sorted(unknown)}")
    log.info("download %s for %s (from_scratch=%s)", what, args.universe, args.from_scratch)

    steps = {
        "constituents": download_constituents,
        "daily": lambda: download_daily(symbols, start, args.end, args.from_scratch),
        "vix": lambda: download_vix(start, args.end, args.from_scratch),
        "rates": lambda: download_rates(start, args.end, args.from_scratch),
        "earnings": lambda: download_earnings(symbols, args.from_scratch),
        "options": lambda: download_options(symbols),
        "intraday": lambda: download_intraday(symbols, args.from_scratch),
    }
    for name in ALL:
        if name in what:
            try:
                steps[name]()
            except Exception:
                log.exception("step %s failed; continuing with the others", name)
    log.info("download finished")


if __name__ == "__main__":
    main()
