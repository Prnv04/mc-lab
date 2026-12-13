"""Partitioned parquet storage and bar validation for the raw data layer."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
PRICES = ["open", "high", "low", "close"]


def validate_bars(df: pd.DataFrame, time_col: str, name: str) -> pd.DataFrame:
    """Schema checks: positive prices, high/low consistent, volume >= 0, unique times.

    Rows with missing or non-positive prices are dropped; small high/low
    inconsistencies (rounding in adjusted data) are repaired; counts are logged.
    """
    if df.empty:
        return df
    n0 = len(df)
    keys = ["symbol", time_col] if "symbol" in df.columns else [time_col]
    df = df.drop_duplicates(subset=keys, keep="last")
    bad = df[PRICES].isna().any(axis=1) | (df[PRICES] <= 0).any(axis=1)
    df = df.loc[~bad].copy()
    hi = df[["open", "close"]].max(axis=1)
    lo = df[["open", "close"]].min(axis=1)
    n_hi = int((df["high"] < hi).sum())
    n_lo = int((df["low"] > lo).sum())
    df["high"] = np.maximum(df["high"], hi)
    df["low"] = np.minimum(df["low"], lo)
    if "volume" in df.columns:
        df["volume"] = df["volume"].fillna(0).clip(lower=0)
    if n0 - len(df) or n_hi or n_lo:
        log.info("%s: dropped %d rows (dupes/bad prices), repaired high %d, low %d",
                 name, n0 - len(df), n_hi, n_lo)
    return df.sort_values(keys).reset_index(drop=True)


def merge_write(path: Path, new: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Merge ``new`` into the parquet file at ``path`` (new rows win), atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old, new], ignore_index=True).drop_duplicates(subset=keys, keep="last")
    new = new.sort_values(keys).reset_index(drop=True)
    tmp = path.with_suffix(".tmp")
    new.to_parquet(tmp, index=False)
    tmp.replace(path)
    return new


def bars_dir(root: Path, source: str, dataset: str, symbol: str) -> Path:
    return root / source / dataset / f"symbol={symbol}"


def write_intraday(root: Path, source: str, dataset: str, df: pd.DataFrame) -> None:
    """Write bars into ``<source>/<dataset>/symbol=X/year=YYYY/part.parquet``."""
    if df.empty:
        return
    for (sym, year), part in df.groupby([df["symbol"], df["timestamp"].dt.year]):
        merge_write(bars_dir(root, source, dataset, str(sym)) / f"year={year}" / "part.parquet",
                    part, ["symbol", "timestamp"])


def read_intraday(root: Path, source: str, dataset: str, symbol: str) -> pd.DataFrame:
    d = bars_dir(root, source, dataset, symbol)
    files = sorted(d.glob("year=*/part.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def intraday_span(root: Path, source: str, dataset: str, symbol: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """First and last stored timestamps (reads only the first and last year files)."""
    files = sorted(bars_dir(root, source, dataset, symbol).glob("year=*/part.parquet"))
    if not files:
        return None
    first = pd.read_parquet(files[0], columns=["timestamp"])["timestamp"].min()
    last = pd.read_parquet(files[-1], columns=["timestamp"])["timestamp"].max()
    return pd.Timestamp(first), pd.Timestamp(last)
