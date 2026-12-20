"""The risk-free rate still updates when FRED refuses the request (no network)."""

from __future__ import annotations

import pandas as pd
import requests

from mclab.data import download as dl
from mclab.data.sources import treasury

CSV = '''Date,"1 Mo","3 Mo","1 Yr"
12/18/2026,4.31,4.42,4.74
12/17/2026,4.31,4.40,4.73
12/16/2026,4.30,,4.69
'''


def test_treasury_csv_is_parsed_in_date_order_without_gaps():
    d = treasury.parse(CSV)
    assert list(d["DGS3MO"]) == [4.40, 4.42] and d["date"].is_monotonic_increasing


def test_rates_fall_back_to_the_treasury(monkeypatch, tmp_path):
    def refused(*a, **k):
        raise requests.HTTPError("403")

    monkeypatch.setattr(dl.fred, "series", refused)
    monkeypatch.setattr(dl.treasury, "rate_3m", lambda start, end=None: treasury.parse(CSV))
    monkeypatch.setattr(dl, "path", lambda key: tmp_path)
    monkeypatch.setattr(dl.manifest, "record", lambda *a, **k: None)
    f = tmp_path / "fred" / "DGS3MO" / "data.parquet"
    f.parent.mkdir(parents=True)
    pd.DataFrame({"date": pd.to_datetime(["2026-12-10"]).astype("datetime64[ns]"), "DGS3MO": [4.35]}).to_parquet(f)
    dl.download_rates("2011-01-01", None, False)
    assert list(pd.read_parquet(f)["DGS3MO"]) == [4.35, 4.40, 4.42]
