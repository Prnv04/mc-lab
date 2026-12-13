"""Scores for probabilistic forecasts given as Monte Carlo samples.

All functions take ``samples`` of shape ``(F, n)`` (one row per forecast) and
outcomes ``y`` of shape ``(F,)``.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def crps(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample CRPS ``E|X - y| - E|X - X'|/2`` (exact for the empirical distribution of the samples)."""
    x = np.sort(samples, axis=1)
    n = x.shape[1]
    i = np.arange(1, n + 1)
    term1 = np.abs(x - y[:, None]).mean(axis=1)
    # E|X - X'| over the empirical distribution = (2 / n^2) sum_i (2i - n - 1) x_(i)
    term2 = (2.0 / n**2) * ((2 * i - n - 1) * x).sum(axis=1)
    return term1 - 0.5 * term2


def log_score(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Negative log predictive density at ``y`` from a Gaussian KDE (Silverman bandwidth); lower is better."""
    n = samples.shape[1]
    sd = samples.std(axis=1)
    iqr = np.subtract(*np.percentile(samples, [75, 25], axis=1)) / 1.349
    h = 0.9 * np.minimum(sd, np.where(iqr > 0, iqr, sd)) * n ** (-0.2)
    dens = stats.norm.pdf((y[:, None] - samples) / h[:, None]).mean(axis=1) / h
    return -np.log(np.maximum(dens, 1e-300))


def pit(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Probability integral transform ``F(y)`` from the samples (midpoint for ties)."""
    below = (samples < y[:, None]).mean(axis=1)
    equal = (samples == y[:, None]).mean(axis=1)
    return below + 0.5 * equal


def covered(pit_values: np.ndarray, level: float) -> np.ndarray:
    """Whether ``y`` falls in the central ``level`` interval (equivalent to the PIT test)."""
    a = (1.0 - level) / 2.0
    return (pit_values >= a) & (pit_values <= 1.0 - a)


def pit_uniformity(pit_values: np.ndarray, bins: int = 10) -> dict[str, float]:
    """Chi-square test of a flat PIT histogram, and the Kolmogorov-Smirnov distance to uniform."""
    counts, _ = np.histogram(pit_values, bins=bins, range=(0, 1))
    chi = stats.chisquare(counts)
    ks = stats.kstest(pit_values, "uniform")
    return {"chi2": float(chi.statistic), "chi2_p": float(chi.pvalue), "ks": float(ks.statistic), "ks_p": float(ks.pvalue)}


def newey_west_var(d: np.ndarray, lags: int | None = None) -> float:
    """Long-run variance of ``d`` with Bartlett weights."""
    d = d - d.mean()
    n = len(d)
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    v = d @ d / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return float(v)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int | None = None) -> dict[str, float]:
    """DM test of equal expected loss; negative ``stat`` means ``a`` is better. Two-sided p-value (normal)."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    d = d[np.isfinite(d)]
    se = np.sqrt(newey_west_var(d, lags) / len(d))
    stat = d.mean() / se if se > 0 else 0.0
    return {"mean_diff": float(d.mean()), "stat": float(stat), "p": float(2 * stats.norm.sf(abs(stat))), "n": len(d)}
