"""Tests for the intraday seasonality helpers."""

import numpy as np
import pandas as pd

from mclab.data.card import seasonality, u_shape_ratio


def test_u_shape_ratio_detects_u_and_flat() -> None:
    m = np.arange(390)
    u = pd.Series(1 + ((m - 195) / 195) ** 2, index=m)
    flat = pd.Series(np.ones(390), index=m)
    assert u_shape_ratio(u) > 1.5
    assert abs(u_shape_ratio(flat) - 1) < 1e-12


def test_seasonality_uses_full_sessions_only() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for day, n in (("2024-01-02", 390), ("2024-11-29", 210)):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
        rows.append(pd.DataFrame({"session": pd.Timestamp(day), "minute": np.arange(n),
                                  "open": close, "close": close}))
    s = seasonality(pd.concat(rows, ignore_index=True))
    assert len(s) == 390
    assert np.isfinite(s.iloc[1:]).all()
