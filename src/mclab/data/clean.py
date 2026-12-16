"""Clean raw data into ``data/processed/`` (``python -m mclab.data.clean``).

- 1-minute bars: regular session only (NYSE calendar, half days handled), a full
  minute grid per session, minutes without trades forward-filled within the
  session (volume 0, ``filled=True``); sessions with under half their minutes
  traded are dropped.
- The last minute close is reconciled against the daily close (tolerance from
  config, default 0.5%); mismatches are logged and written to
  ``results/data_reconcile.csv``.
- Daily bars, the VIX family and rates are copied with a sorted, de-duplicated index.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from mclab.config import load_config, path, report_dir, universe
from mclab.data.store import read_intraday

log = logging.getLogger("mclab.clean")
NY = "America/New_York"
MIN_COVERAGE = 0.5


def schedule(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """NYSE sessions with tz-aware ``market_open`` / ``market_close``."""
    cal = mcal.get_calendar("NYSE")
    return cal.schedule(start_date=start.date(), end_date=end.date())


def session_grid(raw: pd.DataFrame, sched: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Regular-session bars on a full 1-minute grid for each session.

    ``raw`` has a UTC ``timestamp`` (bar start). Bars starting at or after the
    open and before the close are kept. Missing minutes copy the previous close
    (O=H=L=C, volume 0); leading missing minutes use the first traded open.
    """
    stats = {"sessions": 0, "dropped_sessions": 0, "filled_minutes": 0}
    if raw.empty:
        return raw, stats
    raw = raw.set_index("timestamp").sort_index()
    out = []
    for day, row in sched.iterrows():
        o, c = row["market_open"], row["market_close"]
        grid = pd.date_range(o, c, freq="1min", inclusive="left")
        bars = raw.loc[(raw.index >= o) & (raw.index < c)]
        if len(bars) < MIN_COVERAGE * len(grid):
            if len(bars):
                stats["dropped_sessions"] += 1
            continue
        g = bars.reindex(grid)
        filled = g["close"].isna()
        g["close"] = g["close"].ffill().fillna(bars["open"].iloc[0])
        for col in ("open", "high", "low"):
            g[col] = g[col].fillna(g["close"])
        g["volume"] = g["volume"].fillna(0.0)
        for col in ("trades",):
            if col in g.columns:
                g[col] = g[col].fillna(0)
        if "vwap" in g.columns:
            g["vwap"] = g["vwap"].fillna(g["close"])
        g["filled"] = filled.to_numpy()
        g["session"] = pd.Timestamp(day).normalize()
        g["minute"] = np.arange(len(grid))
        stats["sessions"] += 1
        stats["filled_minutes"] += int(filled.sum())
        out.append(g)
    if not out:
        return pd.DataFrame(), stats
    df = pd.concat(out)
    df.index.name = "timestamp"
    df = df.reset_index()
    df["symbol"] = raw["symbol"].iloc[0]
    df["timestamp_ny"] = df["timestamp"].dt.tz_convert(NY)
    cols = ["symbol", "session", "minute", "timestamp", "timestamp_ny", "open", "high", "low", "close",
            "volume", "trades", "vwap", "filled"]
    return df[[c for c in cols if c in df.columns]], stats


def reconcile(bars: pd.DataFrame, daily: pd.DataFrame, tol: float) -> pd.DataFrame:
    """Compare each session's last 1-minute close with the daily close."""
    last = bars.groupby("session")["close"].last().rename("close_1min")
    d = daily.set_index("date")["close"].rename("close_daily")
    j = pd.concat([last, d], axis=1, join="inner")
    j["rel_diff"] = j["close_1min"] / j["close_daily"] - 1
    j["mismatch"] = j["rel_diff"].abs() > tol
    return j.reset_index().rename(columns={"index": "session"})


def intraday_source(symbol: str) -> tuple[str, str]:
    raw = path("data_raw")
    if any((raw / "alpaca" / "bars_1min" / f"symbol={symbol}").glob("year=*/part.parquet")):
        return "alpaca", "bars_1min"
    return "yfinance", "bars_1min"


def clean_symbol(sym: str, daily: pd.DataFrame, tol: float) -> tuple[pd.DataFrame, dict[str, object]] | None:
    """Clean one symbol's 1-minute bars into ``data/processed/bars_1min`` and reconcile them with daily closes."""
    source, dataset = intraday_source(sym)
    bars = read_intraday(path("data_raw"), source, dataset, sym)
    if bars.empty:
        log.warning("no intraday bars for %s", sym)
        return None
    sched = schedule(bars["timestamp"].min().tz_convert(NY), bars["timestamp"].max().tz_convert(NY))
    # a session still in progress (or inside the 15-minute delay of the free feed) is not stored as a full day
    sched = sched[sched["market_close"] <= pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=16)]
    clean, stats = session_grid(bars, sched)
    dup = int(clean.duplicated(["symbol", "timestamp"]).sum())
    nans = int(clean[["open", "high", "low", "close", "volume"]].isna().sum().sum())
    assert dup == 0 and nans == 0, f"{sym}: {dup} duplicate timestamps, {nans} NaNs after cleaning"
    out_dir = path("data_processed") / "bars_1min"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"symbol={sym}.tmp"
    clean.to_parquet(tmp, index=False)
    tmp.replace(out_dir / f"symbol={sym}.parquet")  # the API may be reading the old file
    rec = reconcile(clean, daily[daily["symbol"] == sym], tol).assign(symbol=sym)
    n_bad = int(rec["mismatch"].sum())
    if n_bad:
        log.warning("%s: %d sessions where the last 1-minute close differs from the daily close by > %.1f%%",
                    sym, n_bad, 100 * tol)
    return rec, {**stats, "source": source, "rows": len(clean),
                 "first_session": str(clean["session"].min().date()),
                 "last_session": str(clean["session"].max().date()),
                 "reconcile_mismatches": n_bad, "sessions_reconciled": len(rec),
                 "reconcile_median_abs_diff": float(rec["rel_diff"].abs().median()) if len(rec) else None}


def write_daily(symbols: list[str]) -> pd.DataFrame:
    """``processed/daily.parquet`` (all symbols), the VIX family and rates from the raw files."""
    cfg = load_config()
    raw, proc = path("data_raw"), path("data_processed")
    proc.mkdir(parents=True, exist_ok=True)
    daily = pd.concat([pd.read_parquet(raw / "yfinance" / "daily" / f"symbol={s}" / "data.parquet") for s in symbols])
    daily = daily.drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    frames = {"daily": daily}
    for name, src in (("vix", raw / "yfinance" / "vix" / "data.parquet"),
                      ("rates", raw / "fred" / cfg["data"]["fred_series"] / "data.parquet")):
        if src.exists():
            frames[name] = pd.read_parquet(src).drop_duplicates("date").sort_values("date")
    for name, df in frames.items():
        tmp = proc / f"{name}.tmp"
        df.to_parquet(tmp, index=False)
        tmp.replace(proc / f"{name}.parquet")
    return daily


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tol = load_config()["data"]["reconcile_tolerance"]
    symbols = universe("dev")
    daily = write_daily(symbols)
    report: dict[str, dict] = {}
    recs = []
    for sym in symbols:
        done = clean_symbol(sym, daily, tol)
        if done is None:
            continue
        recs.append(done[0])
        report[sym] = done[1]
        log.info("%s: %s", sym, report[sym])
    out = report_dir()
    out.mkdir(parents=True, exist_ok=True)
    if recs:
        pd.concat(recs).to_csv(out / "data_reconcile.csv", index=False)
    (out / "data_clean_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
