"""3-month Treasury rate from the US Treasury's own CSV: the source of FRED's DGS3MO, used when FRED is unavailable."""

from __future__ import annotations

import io

import pandas as pd
import requests

from mclab.data.sources._net import retry

URL = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all"


def parse(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    out = pd.DataFrame({"date": pd.to_datetime(df["Date"], format="%m/%d/%Y").astype("datetime64[ns]"),
                        "DGS3MO": pd.to_numeric(df["3 Mo"], errors="coerce")})
    return out.dropna().sort_values("date").reset_index(drop=True)


def rate_3m(start: str, end: str | None = None) -> pd.DataFrame:
    """``date, DGS3MO`` in percent from ``start`` on (one request per calendar year)."""
    a, b = pd.Timestamp(start), pd.Timestamp(end) if end else pd.Timestamp.now()

    def call(year: int) -> str:
        r = requests.get(URL.format(year=year), timeout=60, params={
            "type": "daily_treasury_yield_curve", "field_tdr_date_value": year, "_format": "csv"})
        r.raise_for_status()
        return r.text

    df = pd.concat([parse(retry(lambda y=y: call(y), f"Treasury {y}")) for y in range(a.year, b.year + 1)], ignore_index=True)
    return df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True)
