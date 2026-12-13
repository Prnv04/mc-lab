"""S&P 100 and S&P 500 constituents from Wikipedia tables."""

from __future__ import annotations

import io

import pandas as pd
import requests

from mclab.data.sources._net import retry

PAGES = {
    "sp100": "https://en.wikipedia.org/wiki/S%26P_100",
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
}
HEADERS = {"User-Agent": "mclab-research/0.1 (educational data pipeline)"}


def constituents(index: str) -> pd.DataFrame:
    """Current members as ``symbol, name, sector``; Yahoo-style symbols (BRK-B)."""
    html = retry(lambda: requests.get(PAGES[index], headers=HEADERS, timeout=60).text, f"wikipedia {index}")
    for t in pd.read_html(io.StringIO(html)):
        cols = {str(c).lower(): c for c in t.columns}
        if "symbol" in cols:
            name_col = cols.get("security") or cols.get("name")
            sector_col = cols.get("gics sector") or cols.get("sector")
            out = pd.DataFrame({
                "symbol": t[cols["symbol"]].astype(str).str.strip().str.replace(".", "-", regex=False),
                "name": t[name_col] if name_col is not None else "",
                "sector": t[sector_col] if sector_col is not None else "",
            })
            return out.drop_duplicates("symbol").sort_values("symbol").reset_index(drop=True)
    raise ValueError(f"no constituents table found on {PAGES[index]}")
