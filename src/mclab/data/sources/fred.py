"""FRED series from the public CSV endpoint (no key). Adapted from the Volatility project."""

from __future__ import annotations

import io

import pandas as pd
import requests

from mclab.data.sources._net import retry

CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def series(series_id: str, start: str, end: str | None = None) -> pd.DataFrame:
    """One FRED series as ``date, <series_id>``; FRED's '.' missing markers are dropped."""
    params = {"id": series_id, "cosd": start}
    if end:
        params["coed"] = end

    def call() -> str:
        r = requests.get(CSV_URL, params=params, timeout=60)
        r.raise_for_status()
        return r.text

    df = pd.read_csv(io.StringIO(retry(call, f"FRED {series_id}")), na_values=["."])
    df.columns = ["date", series_id]
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df.dropna().reset_index(drop=True)
