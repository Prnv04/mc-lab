"""Monte Carlo Greeks under GBM: finite differences (with and without common
random numbers), pathwise, likelihood-ratio and AAD (see :mod:`mclab.vr.greeks_aad`).

All functions take a :class:`~mclab.vr.problems.GBMProblem` and return units
(per-path or per-sub-batch estimates) of ``dV/dS0`` (delta) or ``dV/dsigma`` (vega).

- **CRN** (common random numbers): the bumped prices reuse the same normals, so
  ``Var[(Y+ - Y-)/2h]`` stays O(1) instead of growing like ``1/h^2``. The same
  idea powers the live advisor: every candidate action is scored on the same paths.
- **Pathwise**: differentiate the payoff along the path; valid for Lipschitz
  payoffs (calls, Asians), invalid for digitals and barriers.
- **Likelihood ratio**: differentiate the density; valid for any payoff,
  usually higher variance.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

import numpy as np

from mclab.mc import rng
from mclab.vr.core import split_seeds

Greek = Literal["delta", "vega"]


def _bumped(problem: Any, greek: Greek, h: float) -> tuple[Any, Any]:
    if greek == "delta":
        return replace(problem, S0=problem.S0 + h), replace(problem, S0=problem.S0 - h)
    return replace(problem, sigma=problem.sigma + h), replace(problem, sigma=problem.sigma - h)


def _drop_cache(p: Any) -> Any:
    p.__dict__.pop("exact", None)
    return p


def finite_difference(problem: Any, n_paths: int, seed: int, greek: Greek = "delta", h: float | None = None,
                      crn: bool = True) -> np.ndarray:
    """Central bump-and-revalue ``(Y(x+h) - Y(x-h)) / 2h`` per path (units)."""
    h = h if h is not None else (0.01 * problem.S0 if greek == "delta" else 0.001)
    up, dn = (_drop_cache(p) for p in _bumped(problem, greek, h))
    s1, s2 = split_seeds(seed, 2)
    n = n_paths // 2  # two revaluations per unit
    Z1 = rng.pseudo_normals(n, problem.dims, s1)
    Z2 = Z1 if crn else rng.pseudo_normals(n, problem.dims, s2)
    return (up.value(Z1) - dn.value(Z2)) / (2 * h)


def _gbm_parts(problem: Any, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = problem.times
    S = problem.paths(Z)
    # dS_t/dsigma = S_t (W_t - sigma t), with W_t = (ln(S_t/S0) - (r - q - sigma^2/2) t) / sigma
    W = (np.log(S[:, 1:] / problem.S0) - (problem.r - problem.q - 0.5 * problem.sigma**2) * t) / problem.sigma
    dS_dsig = S[:, 1:] * (W - problem.sigma * t)
    return S, W, dS_dsig


def pathwise(problem: Any, n_paths: int, seed: int, greek: Greek = "delta") -> np.ndarray:
    """Pathwise estimator for calls, puts and Asian calls (units)."""
    Z = rng.pseudo_normals(n_paths, problem.dims, seed)
    S, _, dS_dsig = _gbm_parts(problem, Z)
    d = problem.disc
    if problem.kind in ("call", "put"):
        sign = 1.0 if problem.kind == "call" else -1.0
        ind = (sign * (S[:, -1] - problem.K) > 0) * sign
        return d * ind * (S[:, -1] / problem.S0 if greek == "delta" else dS_dsig[:, -1])
    if problem.kind == "asian_arith":
        ind = S[:, 1:].mean(axis=1) > problem.K
        dA = S[:, 1:].mean(axis=1) / problem.S0 if greek == "delta" else dS_dsig.mean(axis=1)
        return d * ind * dA
    raise ValueError(f"pathwise not valid for {problem.kind} (discontinuous payoff)")


def likelihood_ratio(problem: Any, n_paths: int, seed: int, greek: Greek = "delta") -> np.ndarray:
    """Likelihood-ratio (score function) estimator, valid for any payoff (units)."""
    Z = rng.pseudo_normals(n_paths, problem.dims, seed)
    y = problem.value(Z)
    dt = np.diff(np.concatenate([[0.0], problem.times]))
    if greek == "delta":
        score = Z[:, 0] / (problem.S0 * problem.sigma * np.sqrt(dt[0]))
    else:
        score = ((Z**2 - 1) / problem.sigma - Z * np.sqrt(dt)).sum(axis=1)
    return y * score


def exact_greek(problem: Any, greek: Greek = "delta", h: float = 1e-4) -> float:
    """Reference Greek: central difference of the exact price (closed forms only)."""
    up, dn = (_drop_cache(p) for p in _bumped(problem, greek, h))
    return (up.exact - dn.exact) / (2 * h)
