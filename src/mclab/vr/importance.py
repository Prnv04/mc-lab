"""Importance sampling by a mean shift ``Z ~ N(theta, I)``.

Estimator: ``Y(Z + theta) * exp(-theta . Z - |theta|^2 / 2)`` with ``Z ~ N(0, I)``.
The shift is chosen by

- ``ghs``: Glasserman-Heidelberger-Shahabuddin optimal drift, the maximizer of
  ``log payoff(z) - |z|^2 / 2`` (for payoffs with a smooth positive part:
  calls, Asians);
- ``ce``: adaptive cross-entropy, ``theta <- E[H W Z] / E[H W]``, with a
  multilevel elite quantile for rare events (uses ``problem.score`` when the
  problem defines one; tail probabilities, digitals).

The pilot draws used to choose ``theta`` are counted in the path budget.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy import optimize

from mclab.mc import rng
from mclab.vr.core import split_seeds


def likelihood_ratio(Z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """``dN(0,I)/dN(theta,I)`` at ``Z + theta`` written in terms of the base draw ``Z``."""
    return np.exp(-Z @ theta - 0.5 * theta @ theta)


def ghs_theta(problem: Any) -> np.ndarray:
    """Maximize ``log Y(z) - |z|^2/2`` over a single path ``z`` (deterministic optimization)."""
    d = problem.dims

    def neg(z: np.ndarray) -> float:
        y = float(problem.value(z[None, :])[0])
        return np.inf if y <= 0 else -(np.log(y) - 0.5 * z @ z)

    start = None
    for c in np.linspace(0.0, 4.0, 41):  # move along the all-ones direction until the payoff is positive
        z0 = np.full(d, c / np.sqrt(d))
        if np.isfinite(neg(z0)):
            start = z0
            break
    if start is None:
        return np.zeros(d)
    res = optimize.minimize(neg, start, method="Nelder-Mead" if d <= 2 else "L-BFGS-B",
                            options={"maxiter": 2000})
    return res.x if np.isfinite(res.fun) else start


def ce_theta(problem: Any, n_pilot: int, seed: int, rho: float = 0.1, iters: int = 6,
             mask: np.ndarray | None = None) -> np.ndarray:
    """Adaptive cross-entropy mean shift (multilevel for rare events).

    ``mask`` (boolean, one entry per dimension) restricts the shift to some
    coordinates; the others stay at 0. Without it, a shift fitted on many
    weakly relevant coordinates (the 32 variance shocks of the Heston call) is
    mostly noise and inflates the likelihood-ratio variance.
    """
    d = problem.dims
    theta = np.zeros(d)
    score = getattr(problem, "score", None)
    target = getattr(problem, "score_level", None)
    per = max(n_pilot // iters, 200)
    for s in split_seeds(seed, iters):
        Z = rng.pseudo_normals(per, d, s)
        X = Z + theta
        S = problem.paths(X)
        lr = likelihood_ratio(Z, theta)
        if score is not None and target is not None:
            sc = score(S)
            gamma = min(np.quantile(sc, 1 - rho), target)
            H = (sc >= gamma).astype(float)
        else:
            H = problem.payoff(S)
        w = H * lr
        if w.sum() <= 0:
            continue
        theta = (w[:, None] * X).sum(axis=0) / w.sum()
        if mask is not None:
            theta = np.where(mask, theta, 0.0)
    return theta


def importance(problem: Any, n_paths: int, seed: int, how: Literal["ghs", "ce"] = "ce",
               pilot_frac: float = 0.1, theta: np.ndarray | None = None, mask: np.ndarray | None = None) -> np.ndarray:
    """IS-weighted payoffs (units)."""
    s_pilot, s_main = split_seeds(seed, 2)
    n_pilot = 0
    if theta is None:
        if how == "ghs":
            theta = ghs_theta(problem)
        else:
            n_pilot = min(max(int(n_paths * pilot_frac), 1200), n_paths // 2)
            theta = ce_theta(problem, n_pilot, s_pilot, mask=mask)
    Z = rng.pseudo_normals(n_paths - n_pilot, problem.dims, s_main)
    return problem.value(Z + theta) * likelihood_ratio(Z, theta)
