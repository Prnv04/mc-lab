"""Empirical intraday variance seasonality ``s(minute)^2`` from cleaned 1-minute bars."""

from __future__ import annotations

import numpy as np
import pandas as pd

SESSION_MINUTES = 390


def minute_variance_weights(bars: pd.DataFrame, smooth: int = 5) -> np.ndarray:
    """Weights ``w_m`` (sum 1) proportional to the mean squared 1-minute log return.

    Uses full 390-minute sessions only, excludes the overnight gap, and applies a
    centred rolling mean of ``smooth`` minutes (edges kept) to reduce noise.
    """
    full = bars.groupby("session")["minute"].transform("size") == SESSION_MINUTES
    b = bars.loc[full].sort_values(["session", "minute"])
    prev = b.groupby("session")["close"].shift(1).fillna(b["open"])
    r2 = np.log(b["close"] / prev) ** 2
    s = r2.groupby(b["minute"]).mean().reindex(range(SESSION_MINUTES)).fillna(0.0)
    if smooth > 1:
        s = s.rolling(smooth, center=True, min_periods=1).mean()
    w = s.to_numpy()
    return w / w.sum()


def flat_weights(n: int = SESSION_MINUTES) -> np.ndarray:
    """Uniform weights (no seasonality), for tests and as a fallback."""
    return np.full(n, 1.0 / n)
