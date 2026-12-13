"""Ensemble of the volatility models (PLAN.md Phase 3, step 3).

Weights are proportional to the inverse of each member's exponentially decayed
mean CRPS over the previous ``window`` days (only scored days, so no
look-ahead). The ensemble distribution is the weighted mixture of the members.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def crps_weights(crps_hist: pd.DataFrame, window: int = 60, decay: float = 0.94) -> pd.DataFrame:
    """Row ``t`` = weights for day ``t`` from member CRPS on days ``t-window .. t-1``; equal when no history."""
    c = crps_hist.to_numpy()
    T, M = c.shape
    w = np.full((T, M), 1.0 / M)
    lam = decay ** np.arange(window)[::-1]  # most recent day gets weight 1
    for t in range(1, T):
        past = c[max(0, t - window): t]
        if not np.isfinite(past).all() or len(past) == 0:
            past = np.where(np.isfinite(past), past, np.nanmean(past, axis=0))
        k = lam[-len(past):]
        m = (k[:, None] * past).sum(axis=0) / k.sum()
        inv = 1.0 / m
        w[t] = inv / inv.sum()
    return pd.DataFrame(w, index=crps_hist.index, columns=crps_hist.columns)


def mixture_counts(weights: np.ndarray, n: int) -> np.ndarray:
    """Integer draw counts per member summing to ``n`` (largest-remainder rounding)."""
    raw = weights * n
    k = np.floor(raw).astype(int)
    k[np.argsort(raw - k)[::-1][: n - k.sum()]] += 1
    return k


def mixture_samples(member_samples: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Rows of the mixture: for each forecast, the first ``count`` draws of each member's (shuffled) samples."""
    F, n = member_samples[0].shape
    out = np.empty((F, n))
    for f in range(F):
        k = mixture_counts(weights[f], n)
        out[f] = np.concatenate([s[f, :c] for s, c in zip(member_samples, k, strict=True)])
    return out
