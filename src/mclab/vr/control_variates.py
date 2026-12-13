"""Control variates ``Y_cv = Y - beta (X - E[X])`` with OLS coefficients.

The coefficients come from a separate pilot sample (``pilot_frac`` of the path
budget, counted in the cost), so the estimator stays unbiased. With
``same_sample=True`` they are fitted on the main sample instead: slightly lower
variance but an O(1/n) bias (documented, tested separately).

Controls are provided by the problem (``problem.controls(S, Z)``):
``ST`` (discounted terminal price), ``geo_asian`` (geometric Asian for the
arithmetic Asian), ``bs_same_normals`` (Black-Scholes under the same shocks for
Heston), ``delta_hedge`` (Clewlow-Carverhill martingale control).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mclab.mc import rng
from mclab.mc.paths import Construction
from mclab.vr.core import split_seeds


def _sample(problem: Any, n: int, seed: int, controls: list[str] | None,
            construction: Construction) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Z = rng.pseudo_normals(n, problem.dims, seed)
    S = problem.paths(Z, construction)
    y = problem.payoff(S)
    ctrl = problem.controls(S, Z)
    names = controls or list(ctrl)
    X = np.column_stack([ctrl[k][0] for k in names])
    mu = np.array([ctrl[k][1] for k in names])
    return y, X, mu


def ols_beta(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Variance-minimizing coefficients (OLS of centred ``y`` on centred ``X``)."""
    Xc = X - X.mean(axis=0)
    return np.linalg.lstsq(Xc, y - y.mean(), rcond=None)[0]


def control_variate(problem: Any, n_paths: int, seed: int, controls: list[str] | None = None,
                    pilot_frac: float = 0.1, same_sample: bool = False,
                    construction: Construction = "standard") -> np.ndarray:
    """Control-variate-adjusted payoffs (units)."""
    s_pilot, s_main = split_seeds(seed, 2)
    if same_sample:
        y, X, mu = _sample(problem, n_paths, s_main, controls, construction)
        return y - (X - mu) @ ols_beta(y, X)
    n_pilot = max(int(n_paths * pilot_frac), 256)
    yp, Xp, _ = _sample(problem, n_pilot, s_pilot, controls, construction)
    beta = ols_beta(yp, Xp)
    y, X, mu = _sample(problem, n_paths - n_pilot, s_main, controls, construction)
    return y - (X - mu) @ beta
