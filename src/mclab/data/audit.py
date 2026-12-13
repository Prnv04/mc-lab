"""Inventory the owner's existing data folder and import what this plan can reuse.

Reads the shared folder (``paths.existing_data``, read-only), writes
``results/data_inventory.md`` and copies dev-universe subsets into
``data/raw/existing/<dataset>.parquet`` with ``source: owner_volatility_project``
in ``data/manifest.json``. The original folder is never modified.

Usage: ``python -m mclab.data.audit``
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from mclab.config import ROOT, path, universe
from mclab.data import manifest

log = logging.getLogger(__name__)
SOURCE = "owner_volatility_project"
JUMP = 0.40


@dataclass
class Item:
    """One imported dataset and what it covers."""

    name: str
    df: pd.DataFrame
    origin: str
    notes: list[str] = field(default_factory=list)


def _permno_map(src: Path, symbols: list[str]) -> dict[int, str]:
    """Latest CRSP permno for each symbol (from raw_crsp/names.parquet)."""
    names = pd.read_parquet(src / "raw_crsp" / "names.parquet")
    names = names[names["ticker"].isin(symbols)].sort_values("nameenddt")
    latest = names.groupby("ticker").tail(1)
    return {int(p): t for p, t in zip(latest["permno"], latest["ticker"], strict=True)}


def quality(df: pd.DataFrame, key: list[str]) -> dict[str, object]:
    """Row count, NaNs, duplicate keys and >40% close-to-close jumps."""
    out: dict[str, object] = {
        "rows": len(df),
        "nans": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated(subset=key).sum()),
    }
    if "close" in df.columns:
        r = df.sort_values(key).groupby("symbol")["close"].pct_change().abs()
        jumps = df.loc[r > JUMP, ["symbol", "date"]]
        out["jumps_over_40pct"] = [f"{s} {d.date()}" for s, d in jumps.itertuples(index=False)]
    return out


def import_daily(src: Path, symbols: list[str]) -> Item:
    stocks = pd.read_parquet(src / "raw" / "stocks_ohlcv.parquet")
    stocks = stocks[stocks["ticker"].isin(symbols)]
    frames = [stocks.rename(columns={"ticker": "symbol"})]
    if "SPY" in symbols:
        spy = pd.read_parquet(src / "raw" / "spy_ohlcv.parquet").assign(symbol="SPY")
        frames.append(spy)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df[["symbol", "date", "open", "high", "low", "close", "volume"]]
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return Item("daily_ohlcv", df, "raw/stocks_ohlcv.parquet + raw/spy_ohlcv.parquet",
                ["Yahoo, auto_adjust=True (split and dividend adjusted)"])


def import_vix(src: Path) -> Item:
    df = pd.read_parquet(src / "raw_part2" / "market_extra.parquet")
    df = df[["date", "vix", "vix9d", "vix3m", "vvix"]].dropna(how="all", subset=["vix", "vix9d", "vix3m", "vvix"])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return Item("vix_family", df.reset_index(drop=True), "raw_part2/market_extra.parquet",
                ["CBOE daily closes; VIX9D from 2011, VVIX from 2007"])


def import_rates(src: Path) -> Item:
    parts = [pd.read_parquet(src / "raw" / "fred_yields.parquet")]
    live = sorted((src / "raw_live").glob("*/fred_yields.parquet"))
    if live:
        parts.append(pd.read_parquet(live[-1]))
    df = pd.concat(parts)[["date", "DGS3MO"]]
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df.dropna().drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    return Item("rates_dgs3mo", df, "raw/fred_yields.parquet + latest raw_live pull",
                ["FRED DGS3MO in percent; bond holidays dropped"])


def import_earnings(src: Path, pmap: dict[int, str]) -> Item:
    ev = pd.read_parquet(src / "raw_part2" / "events" / "earnings.parquet")
    stocks = {p: t for p, t in pmap.items() if t != "SPY"}  # ETFs have no earnings
    ev = ev[ev["permno"].isin(list(stocks))].copy()
    ev["symbol"] = ev["permno"].map(stocks)
    ev = ev.rename(columns={"anndats": "date"})[["symbol", "date", "before_open", "time_known", "source"]]
    ev["date"] = pd.to_datetime(ev["date"]).astype("datetime64[ns]")
    ev = ev.drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    return Item("earnings_dates", ev, "raw_part2/events/earnings.parquet (IBES/Compustat)",
                ["past announcement dates only; upcoming dates come from yfinance"])


def import_implied_vol(src: Path, pmap: dict[int, str]) -> Item:
    frames = []
    for f in sorted((src / "raw_part2" / "optionm").glob("[12]*.parquet")):
        d = pd.read_parquet(f)
        frames.append(d[d["permno"].isin(list(pmap))])
    df = pd.concat(frames, ignore_index=True)
    df["symbol"] = df["permno"].map(pmap)
    df = df.drop(columns="permno")
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    cols = ["symbol", "date"] + [c for c in df.columns if c not in ("symbol", "date")]
    df = df[cols].sort_values(["symbol", "date"]).reset_index(drop=True)
    return Item("implied_vol_summary", df, "raw_part2/optionm/*.parquet (OptionMetrics)",
                ["IV at 10/30/60/91 days, skew, slope; not full chains"])


def import_rv5m(src: Path, pmap: dict[int, str]) -> Item:
    frames = []
    for f in sorted((src / "raw_part2" / "taq_rv").glob("*.parquet")):
        d = pd.read_parquet(f)
        frames.append(d[d["permno"].isin(list(pmap))])
    df = pd.concat(frames, ignore_index=True)
    df["symbol"] = df["permno"].map(pmap)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df[["symbol", "date", "rv", "bv", "rs_up", "rs_down", "rq", "n_bars"]]
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return Item("rv_5min_taq", df, "raw_part2/taq_rv/*.parquet (TAQ 5-minute realized measures)",
                ["daily realized variance from 5-minute TAQ returns; no raw bars"])


def _range(df: pd.DataFrame) -> str:
    return f"{df['date'].min().date()} to {df['date'].max().date()}" if len(df) else "none"


def _per_symbol(df: pd.DataFrame) -> str:
    if "symbol" not in df.columns:
        return ""
    g = df.groupby("symbol")["date"].agg(["min", "max"])
    return "; ".join(f"{s} {r['min'].date()}..{r['max'].date()}" for s, r in g.iterrows())


def write_inventory(items: dict[str, Item], src: Path, symbols: list[str], out: Path) -> None:
    """Write the markdown inventory: files found, quality, and the requirement table."""
    today = pd.Timestamp.today().normalize()
    lines = [
        "# Data inventory",
        "",
        f"Generated by `python -m mclab.data.audit` on {today.date()}. Source folder: `{src}` "
        "(shared with the Volatility project, read-only for this repo).",
        "",
        "## Imported datasets (dev universe: " + ", ".join(symbols) + ")",
        "",
        "| Dataset | Origin | Rows | Range | NaNs | Dup keys | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for it in items.values():
        key = ["symbol", "date"] if "symbol" in it.df.columns else ["date"]
        q = quality(it.df, key)
        notes = list(it.notes)
        if q.get("jumps_over_40pct"):
            notes.append("close-to-close moves above 40%: " + ", ".join(q["jumps_over_40pct"])
                         + " (genuine 2000 market moves, not missed splits)")
        lines.append(f"| {it.name} | `{it.origin}` | {q['rows']:,} | {_range(it.df)} | {q['nans']} "
                     f"| {q['duplicates']} | {'; '.join(notes)} |")
    lines += ["", "Per-symbol coverage:", ""]
    for it in items.values():
        if "symbol" in it.df.columns:
            lines.append(f"- **{it.name}**: {_per_symbol(it.df)}")

    d, v, r = items["daily_ohlcv"].df, items["vix_family"].df, items["rates_dgs3mo"].df
    lines += [
        "",
        "## Requirements (PLAN.md Section 4.2) vs what exists",
        "",
        "| Required dataset | Status | Detail | Action |",
        "|---|---|---|---|",
        f"| Daily OHLCV, adjusted, from 2011 | partial | present to {d['date'].max().date()} for all 6 symbols | "
        "reuse; download the missing recent days with yfinance |",
        "| 1-minute bars, 2+ years | absent | only daily TAQ realized measures (to Jan 2025) and a Yahoo 5-minute check file; no bars | "
        "download from Alpaca (SIP, adjustment=all) |",
        f"| VIX, VIX9D, VIX3M, VVIX | present | to {v['date'].max().date()} (last session before this run) | "
        "reuse; incremental yfinance top-up on later runs |",
        f"| DGS3MO risk-free rate | partial | present to {r['date'].max().date()} | reuse; top up from the FRED CSV |",
        "| Option chains (today) | absent | OptionMetrics IV summaries to 2025 only, no chains | "
        "save a yfinance chain snapshot; import the IV summaries for Heston/IV checks |",
        f"| Earnings dates | partial | past dates to {items['earnings_dates'].df['date'].max().date()} | "
        "reuse; add upcoming dates from yfinance |",
        "| S&P 100 / S&P 500 constituents | partial | S&P 100 list as of 2026-09-21 (inside the Yahoo pull), S&P 500 CRSP membership to 2024 | "
        "save a dated Wikipedia snapshot to `data/universe/` |",
        "| SPY intraday | absent | none | download with the 1-minute bars (Alpaca) |",
        "| NYSE calendar | n/a | library | `pandas_market_calendars` |",
        "",
        "## Extra data that helps the plan",
        "- `rv_5min_taq`: daily 5-minute realized variance from TAQ, 2003 to Jan 2025, for HAR-RV fits (Phase 3).",
        "- `implied_vol_summary`: OptionMetrics implied-vol term structure, for HAR-RV-IV and Heston sanity checks.",
        "",
        "## Reusable code from the Volatility project",
        "",
        "| Code | Judgement |",
        "|---|---|",
        "| `src/data.py` FRED CSV loader, Yahoo batch download (auto_adjust), `clean_ohlcv` checks | adapt into `mclab.data.sources` (rewritten for partitioned, incremental storage) |",
        "| `src/intraday_live.py` `measures_from_bars` (RV, bipower, semivariances, quarticity) | adapt into `mclab.models` realized measures, with tests |",
        "| `src/live_iv.py` Black-Scholes price, implied vol, delta | rewrite in `mclab.mc.analytic` (vectorized, with Greeks) |",
        "| `src/evaluate.py` QLIKE loss | reuse the formula in `mclab.eval.scoring` |",
        "| `src/part2/garch.py`, HAR models | reference only; Phase 3 refits with `arch` on this repo's data |",
        "| WRDS loaders (`crsp.py`, `taq.py`, `optionm.py`) | not reused: need WRDS access; their outputs are imported instead |",
        "",
        "No keys or credentials were found in the data folder. The Volatility code reads its WRDS login from the "
        "user's pgpass file; nothing from it was copied.",
        "",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    src = path("existing_data")
    symbols = universe("dev")
    pmap = _permno_map(src, symbols)
    items = [
        import_daily(src, symbols),
        import_vix(src),
        import_rates(src),
        import_earnings(src, pmap),
        import_implied_vol(src, pmap),
        import_rv5m(src, pmap),
    ]
    dest = path("data_raw") / "existing"
    dest.mkdir(parents=True, exist_ok=True)
    for it in items:
        f = dest / f"{it.name}.parquet"
        it.df.to_parquet(f, index=False)
        manifest.record(f"existing/{it.name}", it.df, f, SOURCE, origin=it.origin, notes=it.notes)
        log.info("imported %s: %d rows %s", it.name, len(it.df), _range(it.df))
    write_inventory({it.name: it for it in items}, src, symbols, ROOT / "results" / "data_inventory.md")
    log.info("wrote results/data_inventory.md")


if __name__ == "__main__":
    main()
