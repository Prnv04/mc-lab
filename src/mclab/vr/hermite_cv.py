"""Hermite polynomial-chaos control variates (and a learned degree-2 chaos variant).

Probabilists' Hermite polynomials ``He_k`` of independent standard normals have
mean 0 for ``k >= 1``, so they are free control variates with known means.
Controls:

- ``He_k(xi)`` for ``k = 1..K`` where ``xi = W_T / sqrt(T)`` is the normalized
  terminal Brownian value (for Heston: the normalized sum of the price shocks);
- ``He_1(Z_i)`` and ``He_2(Z_i)`` for the first ``n_dims`` individual normals;
- ``learned=True`` adds the degree-2 cross terms ``Z_i Z_j`` (``i < j``) of the
  first ``n_dims`` normals and fits the coefficients by ridge regression on the
  pilot sample: a small learned (regression) control variate.

Coefficients come from a pilot sample (counted in the budget), so the
estimator is unbiased.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.polynomial import hermite_e as H

from mclab.mc import rng
from mclab.vr.core import split_seeds


def terminal_driver(problem: Any, Z: np.ndarray) -> np.ndarray:
    """Standard normal driving the terminal value under the standard construction."""
    m = getattr(problem, "m", Z.shape[1])
    if Z.shape[1] == 2 * m and hasattr(problem, "p"):  # Heston: rho Zv + sqrt(1-rho^2) Zs, summed
        rho = problem.p.rho
        w = rho * Z[:, :m] + np.sqrt(1 - rho**2) * Z[:, m:]
        return w.sum(axis=1) / np.sqrt(m)
    return Z.sum(axis=1) / np.sqrt(Z.shape[1])


def features(problem: Any, Z: np.ndarray, K: int, n_dims: int, learned: bool) -> np.ndarray:
    xi = terminal_driver(problem, Z)
    cols = [H.hermeval(xi, [0] * k + [1]) for k in range(1, K + 1)]
    d = min(n_dims, Z.shape[1])
    if Z.shape[1] > 1:
        for i in range(d):
            cols += [Z[:, i], Z[:, i] ** 2 - 1]
        if learned:
            cols += [Z[:, i] * Z[:, j] for i in range(d) for j in range(i + 1, d)]
    return np.column_stack(cols)


def hermite_cv(problem: Any, n_paths: int, seed: int, K: int = 6, n_dims: int = 4, learned: bool = False,
               pilot_frac: float = 0.1, ridge: float = 1e-6) -> np.ndarray:
    """Hermite-CV-adjusted payoffs (units)."""
    s_pilot, s_main = split_seeds(seed, 2)
    n_pilot = max(int(n_paths * pilot_frac), 512)
    Zp = rng.pseudo_normals(n_pilot, problem.dims, s_pilot)
    Fp = features(problem, Zp, K, n_dims, learned)
    yp = problem.value(Zp)
    A = Fp.T @ Fp + ridge * len(yp) * np.eye(Fp.shape[1])
    beta = np.linalg.solve(A, Fp.T @ (yp - yp.mean()))
    Z = rng.pseudo_normals(n_paths - n_pilot, problem.dims, s_main)
    return problem.value(Z) - features(problem, Z, K, n_dims, learned) @ beta
