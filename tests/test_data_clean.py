"""Tests for bar validation, partitioned storage and session cleaning."""

import pandas as pd

from mclab.data.clean import reconcile, schedule, session_grid
from mclab.data.sources._net import RateLimiter
from mclab.data.store import intraday_span, read_intraday, validate_bars, write_intraday


def _raw_day() -> pd.DataFrame:
    # 2024-11-29 is a NYSE half day (close 13:00 ET = 18:00 UTC).
    ts = pd.date_range("2024-11-29 14:25", "2024-11-29 18:10", freq="1min", tz="UTC")
    df = pd.DataFrame({"symbol": "X", "timestamp": ts, "open": 100.0, "high": 100.5,
                       "low": 99.5, "close": 100.2, "volume": 10.0})
    return df.drop(index=[20, 21, 22]).reset_index(drop=True)  # three minutes without trades


def test_validate_repairs_and_dedupes() -> None:
    df = pd.DataFrame({"symbol": ["X"] * 3, "timestamp": pd.to_datetime(["2024-01-02"] * 2 + ["2024-01-03"], utc=True),
                       "open": [1.0, 1.0, -1.0], "high": [0.9, 0.9, 1.0], "low": [0.8, 0.8, 0.5],
                       "close": [1.0, 1.0, 1.0], "volume": [5, 5, 5]})
    out = validate_bars(df, "timestamp", "t")
    assert len(out) == 1
    assert out["high"].iloc[0] >= 1.0


def test_session_grid_half_day_and_fill() -> None:
    raw = _raw_day()
    sched = schedule(pd.Timestamp("2024-11-29"), pd.Timestamp("2024-11-29"))
    clean, stats = session_grid(raw, sched)
    assert len(clean) == 210  # 09:30-13:00 ET
    assert clean["timestamp_ny"].iloc[0].strftime("%H:%M") == "09:30"
    assert clean["timestamp_ny"].iloc[-1].strftime("%H:%M") == "12:59"
    assert not clean[["open", "close", "volume"]].isna().any().any()
    assert not clean.duplicated("timestamp").any()
    assert stats["filled_minutes"] == 3
    filled = clean[clean["filled"]]
    assert (filled["volume"] == 0).all()


def test_reconcile_flags_mismatch() -> None:
    raw = _raw_day()
    sched = schedule(pd.Timestamp("2024-11-29"), pd.Timestamp("2024-11-29"))
    clean, _ = session_grid(raw, sched)
    daily = pd.DataFrame({"date": [pd.Timestamp("2024-11-29")], "close": [110.0]})
    rec = reconcile(clean, daily, 0.005)
    assert bool(rec["mismatch"].iloc[0])


def test_partitioned_roundtrip_is_idempotent(tmp_path) -> None:
    raw = _raw_day()
    write_intraday(tmp_path, "src", "bars", raw)
    write_intraday(tmp_path, "src", "bars", raw)  # re-run adds nothing
    back = read_intraday(tmp_path, "src", "bars", "X")
    assert len(back) == len(raw)
    span = intraday_span(tmp_path, "src", "bars", "X")
    assert span is not None and span[0] == raw["timestamp"].min()


def test_rate_limiter_allows_burst_under_cap() -> None:
    rl = RateLimiter(5, 60)
    for _ in range(5):
        rl.wait()
