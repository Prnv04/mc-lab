"""Rest-of-day volatility (PLAN.md Phase 3, step 2).

``sigma_rem^2 = var_oc * W_rem(tau) * f``, where ``W_rem(tau)`` is the share of
the session's variance still to come after minute ``tau`` (from the empirical
U-shaped seasonality of the *previous* sessions only) and ``f`` is a shrunk
update by how volatile today has been so far:

    ratio = RV5_so_far / (k_rv * var_oc * W_done),   f = ratio ** (W_done / (W_done + kappa)).

``kappa`` sets the shrinkage: ``kappa -> inf`` ignores today, ``kappa -> 0`` trusts
today's ratio fully. ``k_rv = E[RV5] / E[r_oc^2]`` converts the open-to-close
variance into the expected 5-minute RV.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SESSION_MINUTES = 390


def minute_sq_returns(bars: pd.DataFrame) -> pd.DataFrame:
    """Squared 1-minute log returns per full session (rows = sessions, 390 columns)."""
    full = bars.groupby("session")["minute"].transform("size") == SESSION_MINUTES
    b = bars.loc[full]
    prev = b.groupby("session")["close"].shift(1).fillna(b["open"])
    r2 = np.log(b["close"] / prev) ** 2
    return r2.set_axis(pd.MultiIndex.from_arrays([b["session"], b["minute"]])).unstack("minute")


def prior_weights(msq: pd.DataFrame, window: int = 60, min_sessions: int = 20, smooth: int = 5) -> pd.DataFrame:
    """For each session, seasonality weights (sum 1) from the previous ``window`` sessions only."""
    m = msq.rolling(window, min_periods=min_sessions).mean().shift(1)
    if smooth > 1:
        m = m.T.rolling(smooth, center=True, min_periods=1).mean().T
    return m.div(m.sum(axis=1), axis=0)


def remaining_share(w: np.ndarray, tau: int) -> float:
    """Share of the session's variance after minute ``tau`` (minutes ``tau..389``)."""
    return float(np.sum(w[tau:]))


def shrink_factor(rv_so_far: np.ndarray, expected_so_far: np.ndarray, w_done: np.ndarray, kappa: float) -> np.ndarray:
    """``ratio ** phi`` with ``phi = W_done / (W_done + kappa)``; ``kappa = inf`` gives 1."""
    if np.isinf(kappa):
        return np.ones_like(np.asarray(rv_so_far, dtype=float))
    ratio = np.clip(rv_so_far / np.maximum(expected_so_far, 1e-300), 1e-3, 1e3)
    return ratio ** (w_done / (w_done + kappa))


def rest_of_day_variance(var_oc: np.ndarray, w: np.ndarray, tau: int, rv5_so_far: np.ndarray,
                         k_rv: np.ndarray, kappa: float) -> np.ndarray:
    """Variance of ``log(close / price at minute tau)`` for each row (``w`` is per-row weights)."""
    w = np.atleast_2d(w)
    w_rem = w[:, tau:].sum(axis=1)
    w_done = 1.0 - w_rem
    f = shrink_factor(rv5_so_far, k_rv * var_oc * w_done, w_done, kappa)
    return var_oc * w_rem * f
