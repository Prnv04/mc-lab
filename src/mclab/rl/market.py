"""Intraday market model the advisor is trained and evaluated in.

A trading day is split into ``n`` decision intervals. Prices follow simple returns

    S_{k+1} = S_k * (1 + mu_k + sqrt(var_k) * eps_k),

with unit-variance innovations ``eps`` (normal, or Student-t through the inverse
CDF of the same normals, so every variance-reduction scheme on the normals still
applies). With ``mu = 0`` the price is an exact martingale, which is what the
zero-drift sanity checks rely on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.special import ndtr

SESSION_MINUTES = 390


@dataclass(frozen=True)
class Day:
    """One simulated session, seen from the open.

    ``var``: per-interval variance of the simple return; ``volume``: expected
    shares traded per interval; ``mu``: per-interval expected return (0 unless a
    validated signal says otherwise); ``nu``: Student-t degrees of freedom
    (``inf`` for normal); ``extra``: day-level features shown to learned
    policies (VIX level and change, spread in bp, SPY return).
    """

    S0: float
    var: np.ndarray
    volume: np.ndarray
    mu: np.ndarray
    nu: float = np.inf
    extra: np.ndarray = field(default_factory=lambda: np.zeros(4))

    @property
    def n(self) -> int:
        return len(self.var)

    @property
    def sigma_day(self) -> float:
        return float(np.sqrt(self.var.sum()))


def interval_weights(minute_weights: np.ndarray, dt: int) -> np.ndarray:
    """Sum 390 per-minute variance weights into ``390 / dt`` interval weights."""
    if SESSION_MINUTES % dt:
        raise ValueError("dt must divide 390")
    w = np.asarray(minute_weights, dtype=float).reshape(-1, dt).sum(axis=1)
    return w / w.sum()


def gbm_day(S0: float, sigma_day: float, dt: int = 5, mu_day: float = 0.0, weights: np.ndarray | None = None,
            daily_volume: float = 7.8e6, nu: float = np.inf, extra: np.ndarray | None = None) -> Day:
    """A day with total open-to-close variance ``sigma_day**2`` spread by ``weights`` (flat by default)."""
    n = SESSION_MINUTES // dt
    w = np.full(n, 1.0 / n) if weights is None else np.asarray(weights, dtype=float)
    if len(w) != n:
        raise ValueError("weights must have one entry per interval")
    return Day(S0=float(S0), var=sigma_day**2 * w, volume=np.full(n, daily_volume / n),
               mu=np.full(n, mu_day / n), nu=nu, extra=np.zeros(4) if extra is None else np.asarray(extra, float))


def innovations(z: np.ndarray, nu: float) -> np.ndarray:
    """Unit-variance innovations from standard normals (identity when ``nu`` is infinite)."""
    if not np.isfinite(nu):
        return z
    return stats.t.ppf(ndtr(z), nu) * np.sqrt((nu - 2.0) / nu)


def price_paths(day: Day, z: np.ndarray, t0: int = 0, S_start: np.ndarray | float | None = None) -> np.ndarray:
    """Prices at intervals ``t0..n`` from normals ``z`` of shape ``(P, n - t0)``; shape ``(P, n - t0 + 1)``."""
    eps = innovations(z, day.nu)
    k = slice(t0, day.n)
    gross = np.maximum(1.0 + day.mu[k] + np.sqrt(day.var[k]) * eps, 1e-6)
    S_start = day.S0 if S_start is None else S_start
    S = np.empty((z.shape[0], gross.shape[1] + 1))
    S[:, 0] = S_start
    S[:, 1:] = np.asarray(S_start).reshape(-1, 1) * np.cumprod(gross, axis=1)
    return S
