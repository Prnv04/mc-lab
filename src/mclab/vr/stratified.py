"""Stratified sampling of the terminal Brownian value, and Latin hypercube sampling.

``stratified``: with the Brownian-bridge construction the first normal drives
``W_T`` (for one-step problems the constructions coincide). It is split into
``K`` equiprobable strata through stratified uniforms ``(k + U)/K`` and the
inverse CDF; the rest of the path is filled conditionally by the bridge.
Allocation is proportional (``n/K`` per stratum) or Neyman (``n_k`` proportional
to the stratum standard deviation, from a pilot counted in the budget). The
estimate is ``sum_k p_k mean_k`` with stderr ``sqrt(sum_k p_k^2 s_k^2 / n_k)``.

``latin_hypercube``: every dimension stratified into ``n`` cells with
independent random permutations; error bars from independent sub-batches.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from mclab.mc import rng
from mclab.vr.core import SUB_BATCHES, split_seeds


def _construction(problem: Any) -> str:
    return "brownian_bridge" if getattr(problem, "kind", None) is not None or problem.dims == 1 else "standard"


def _stratum_values(problem: Any, k: int, K: int, n: int, g: np.random.Generator) -> np.ndarray:
    u = (k + g.random(n)) / K
    Z = g.standard_normal((n, problem.dims))
    Z[:, 0] = rng.uniforms_to_normals(u)
    return problem.value(Z, _construction(problem))


def stratified(problem: Any, n_paths: int, seed: int, K: int = 64,
               alloc: Literal["proportional", "neyman"] = "proportional",
               pilot_frac: float = 0.1) -> tuple[float, float]:
    """Stratified estimate ``(value, stderr)``."""
    s_pilot, s_main = split_seeds(seed, 2)
    p = 1.0 / K
    if alloc == "neyman":
        n_pilot = max(int(n_paths * pilot_frac), 8 * K)
        gp = rng.generator(s_pilot)
        sd = np.array([_stratum_values(problem, k, K, n_pilot // K, gp).std(ddof=1) for k in range(K)])
        # strata with no pilot variance get the 2-path minimum, not an equal share
        sd = np.where(sd > 0, sd, 1e-9 * sd.max()) if (sd > 0).any() else np.ones(K)
        n_main = n_paths - n_pilot
        n_k = np.maximum((n_main * sd / sd.sum()).astype(int), 2)
    else:
        n_k = np.full(K, max(n_paths // K, 2))
    g = rng.generator(s_main)
    means, vars_ = np.empty(K), np.empty(K)
    for k in range(K):
        y = _stratum_values(problem, k, K, int(n_k[k]), g)
        means[k], vars_[k] = y.mean(), y.var(ddof=1)
    return float(p * means.sum()), float(np.sqrt((p**2 * vars_ / n_k).sum()))


def lhs_normals(n: int, d: int, g: np.random.Generator) -> np.ndarray:
    """Latin hypercube sample mapped to normals."""
    u = (np.argsort(g.random((n, d)), axis=0) + g.random((n, d))) / n
    return rng.uniforms_to_normals(u)


def latin_hypercube(problem: Any, n_paths: int, seed: int) -> np.ndarray:
    """Estimates of ``SUB_BATCHES`` independent LHS sub-batches (units)."""
    per = n_paths // SUB_BATCHES
    out = [problem.value(lhs_normals(per, problem.dims, rng.generator(s)), _construction(problem))
           for s in split_seeds(seed, SUB_BATCHES)]
    return np.array([o.mean() for o in out])
