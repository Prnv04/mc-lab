"""Tests for the data inventory checks and manifest."""

import pandas as pd

from mclab.data import manifest
from mclab.data.audit import quality


def _bars() -> pd.DataFrame:
    return pd.DataFrame({
        "symbol": ["A", "A", "A", "B", "B"],
        "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-03", "2024-01-02", "2024-01-03"]),
        "close": [100.0, 50.0, 50.0, 10.0, 10.5],
    })


def test_quality_flags_duplicates_and_jumps() -> None:
    q = quality(_bars(), ["symbol", "date"])
    assert q["rows"] == 5
    assert q["duplicates"] == 1
    assert q["jumps_over_40pct"] == ["A 2024-01-03"]


def test_checksum_is_deterministic_and_sensitive() -> None:
    a = _bars()
    b = a.copy()
    assert manifest.frame_checksum(a) == manifest.frame_checksum(b)
    b.loc[0, "close"] = 101.0
    assert manifest.frame_checksum(a) != manifest.frame_checksum(b)


def test_pick_expiries_spans_term_structure() -> None:
    import pandas as pd

    from mclab.data.sources.yfinance_src import pick_expiries

    today = pd.Timestamp("2026-12-13")
    weekly = pd.bdate_range("2026-12-14", "2028-01-31", freq="W-FRI").strftime("%Y-%m-%d").tolist()
    out = pick_expiries(weekly, today)
    days = [(pd.Timestamp(d) - today).days for d in out]
    assert sum(d <= 30 for d in days) == 4
    assert max(days) > 300 and max(days) <= 400
    months = [d[:7] for d in out if (pd.Timestamp(d) - today).days > 30]
    assert len(months) == len(set(months))
