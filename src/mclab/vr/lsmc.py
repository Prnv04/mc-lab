"""Least-squares Monte Carlo (Longstaff and Schwartz 2001) for American puts.

Two passes: the exercise policy (regression of discounted continuation values
on the basis ``1, x, x^2, x^3`` of ``x = S/K`` over in-the-money paths, backward
in time) is fitted on a pilot set, then applied to independent paths. The
out-of-sample estimate is low-biased (the fitted policy is sub-optimal) and the
exercise grid is Bermudan (``m`` dates), so it sits slightly below the American
binomial price: the documented LSMC bias.

``control=True`` subtracts the European put on the same paths (discounted
``(K - S_T)^+`` with its Black-Scholes mean): a control variate that removes
most of the variance. LSMC is approximate dynamic programming, the bridge to
the RL advisor in Phase 4.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mclab.mc import rng
from mclab.vr.control_variates import ols_beta
from mclab.vr.core import split_seeds


def _basis(x: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones_like(x), x, x**2, x**3])


def fit_policy(problem: Any, n: int, seed: int) -> list[np.ndarray | None]:
    """Regression coefficients per exercise date (``None`` where too few paths are in the money)."""
    S = problem.paths(rng.pseudo_normals(n, problem.dims, seed))
    K, r = problem.K, problem.r
    dt = problem.T / problem.m
    cash = np.maximum(K - S[:, -1], 0.0)
    coefs: list[np.ndarray | None] = [None] * (problem.m + 1)
    for k in range(problem.m - 1, 0, -1):
        cash *= np.exp(-r * dt)
        itm = K - S[:, k] > 0
        if itm.sum() < 10:
            continue
        b = np.linalg.lstsq(_basis(S[itm, k] / K), cash[itm], rcond=None)[0]
        coefs[k] = b
        exercise = np.zeros(n, dtype=bool)
        exercise[itm] = (K - S[itm, k]) > _basis(S[itm, k] / K) @ b
        cash[exercise] = K - S[exercise, k]
    return coefs


def apply_policy(problem: Any, S: np.ndarray, coefs: list[np.ndarray | None]) -> np.ndarray:
    """Discounted cash flows of the fitted exercise policy on independent paths."""
    K, r = problem.K, problem.r
    dt = problem.T / problem.m
    n = S.shape[0]
    value = np.zeros(n)
    alive = np.ones(n, dtype=bool)
    for k in range(1, problem.m + 1):
        intrinsic = np.maximum(K - S[:, k], 0.0)
        if k == problem.m:
            ex = alive & (intrinsic > 0)
        else:
            b = coefs[k]
            if b is None:
                continue
            ex = alive & (intrinsic > 0) & (intrinsic > _basis(S[:, k] / K) @ b)
        value[ex] = intrinsic[ex] * np.exp(-r * k * dt)
        alive &= ~ex
    return value


def lsmc(problem: Any, n_paths: int, seed: int, control: bool = False, pilot_frac: float = 0.25) -> np.ndarray:
    """American put by out-of-sample LSMC (units), optionally with the European-put control variate."""
    s_fit, s_cv, s_main = split_seeds(seed, 3)
    n_fit = max(int(n_paths * pilot_frac), 2000)
    coefs = fit_policy(problem, n_fit, s_fit)
    S = problem.paths(rng.pseudo_normals(n_paths - n_fit, problem.dims, s_main))
    y = apply_policy(problem, S, coefs)
    if not control:
        return y
    disc = np.exp(-problem.r * problem.T)
    euro = disc * np.maximum(problem.K - S[:, -1], 0.0)
    Sp = problem.paths(rng.pseudo_normals(2000, problem.dims, s_cv))  # pilot for beta
    beta = ols_beta(apply_policy(problem, Sp, coefs), (disc * np.maximum(problem.K - Sp[:, -1], 0.0))[:, None])
    return y - beta[0] * (euro - problem.european)
