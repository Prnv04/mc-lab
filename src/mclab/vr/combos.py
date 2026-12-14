"""Combinations of variance-reduction methods (E3).

- ``rqmc_cv``: randomized QMC (Brownian bridge or PCA paths) with control
  variates; coefficients from a separate pseudo-random pilot, so each
  scrambling's mean stays unbiased;
- ``is_cv``: cross-entropy importance sampling with control variates applied
  to the weighted sample (``E_Q[X w] = E_P[X]``);
- ``conditional_qmc``: conditional Monte Carlo for the Heston call (Black-Scholes
  given the variance path) with the variance shocks from scrambled Sobol points.

All return units whose mean is the estimate (per-scrambling means for RQMC).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mclab.mc import rng
from mclab.mc.paths import Construction
from mclab.vr.conditional import heston_conditional
from mclab.vr.control_variates import _sample, ols_beta
from mclab.vr.core import SUB_BATCHES, split_seeds
from mclab.vr.importance import ce_theta, likelihood_ratio


def _controls(problem: Any, S: np.ndarray, Z: np.ndarray, names: list[str] | None):
    ctrl = problem.controls(S, Z)
    names = names or list(ctrl)
    return np.column_stack([ctrl[k][0] for k in names]), np.array([ctrl[k][1] for k in names])


def rqmc_cv(problem: Any, n_paths: int, seed: int, construction: Construction = "brownian_bridge",
            controls: list[str] | None = None, pilot: int = 1024) -> np.ndarray:
    s_pilot, s_main = split_seeds(seed, 2)
    yp, Xp, _ = _sample(problem, pilot, s_pilot, controls, construction)
    beta = ols_beta(yp, Xp)
    per = 2 ** int(np.floor(np.log2(max((n_paths - pilot) // SUB_BATCHES, 2))))
    out = []
    for s in split_seeds(s_main, SUB_BATCHES):
        Z = rng.sobol_normals(per, problem.dims, s)
        S = problem.paths(Z, construction)
        X, mu = _controls(problem, S, Z, controls)
        out.append((problem.payoff(S) - (X - mu) @ beta).mean())
    return np.array(out)


def is_cv(problem: Any, n_paths: int, seed: int, controls: list[str] | None = None, pilot_frac: float = 0.1,
          mask: np.ndarray | None = None) -> np.ndarray:
    s_theta, s_beta, s_main = split_seeds(seed, 3)
    n_pilot = min(max(int(n_paths * pilot_frac), 1200), n_paths // 3)
    theta = ce_theta(problem, n_pilot, s_theta, mask=mask)

    def weighted(n: int, s: int):
        Z = rng.pseudo_normals(n, problem.dims, s)
        S = problem.paths(Z + theta)
        w = likelihood_ratio(Z, theta)
        X, mu = _controls(problem, S, Z + theta, controls)
        return problem.payoff(S) * w, X * w[:, None], mu

    yp, Xp, _ = weighted(max(n_pilot // 2, 256), s_beta)
    beta = ols_beta(yp, Xp)
    y, X, mu = weighted(n_paths - n_pilot - max(n_pilot // 2, 256), s_main)
    return y - (X - mu) @ beta


def price_mask(problem: Any) -> np.ndarray:
    """Heston: shift only the price shocks (second half of the normals)."""
    m = problem.dims // 2
    return np.r_[np.zeros(m, bool), np.ones(m, bool)]


def conditional_qmc(problem: Any, n_paths: int, seed: int) -> np.ndarray:
    per = 2 ** int(np.floor(np.log2(max(n_paths // SUB_BATCHES, 2))))
    return np.array([_cond_sobol(problem, per, s).mean() for s in split_seeds(seed, SUB_BATCHES)])


def _cond_sobol(problem: Any, n: int, seed: int) -> np.ndarray:
    """``heston_conditional`` with Sobol variance shocks (the price shocks are integrated out)."""
    return heston_conditional(problem, n, seed, Zv=rng.sobol_normals(n, problem.m, seed))
