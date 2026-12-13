"""Moment matching and the empirical martingale correction (Duan and Simonato 1998).

Within each sub-batch the normals are standardized column by column (sample
mean 0, variance 1), then every simulated price column is rescaled so its
discounted sample mean equals ``S0`` (an empirical martingale). Both steps make
the estimator slightly biased, O(1/n) per sub-batch; error bars come from
``SUB_BATCHES`` independent sub-batches.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mclab.mc import rng
from mclab.vr.core import SUB_BATCHES, split_seeds


def matched_normals(n: int, d: int, seed: int) -> np.ndarray:
    z = rng.pseudo_normals(n, d, seed)
    return (z - z.mean(axis=0)) / z.std(axis=0)


def empirical_martingale(S: np.ndarray, S0: float, r: float, times: np.ndarray, q: float = 0.0) -> np.ndarray:
    """Rescale each date so that ``mean(e^{-(r-q)t} S_t) = S0``."""
    growth = np.exp((r - q) * np.asarray(times))
    out = S.copy()
    out[:, 1:] *= (S0 * growth / S[:, 1:].mean(axis=0))[None, :]
    return out


def moment_matching(problem: Any, n_paths: int, seed: int, martingale: bool = True) -> np.ndarray:
    """Sub-batch estimates (units)."""
    per = max(n_paths // SUB_BATCHES, 16)
    out = []
    for s in split_seeds(seed, SUB_BATCHES):
        Z = matched_normals(per, problem.dims, s)
        S = problem.paths(Z)
        if martingale and hasattr(problem, "r"):
            S = empirical_martingale(S, problem.S0, problem.r, problem.times, getattr(problem, "q", 0.0))
        out.append(problem.payoff(S).mean())
    return np.array(out)
