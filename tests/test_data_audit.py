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
