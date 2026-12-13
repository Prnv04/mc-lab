"""Plain Monte Carlo (the baseline) and antithetic variates.

Antithetic variates use the pairs ``(Z, -Z)``; the unit is the pair average and
costs two paths. They help when the payoff is monotone in ``Z`` (calls, puts,
Asians) and fail for symmetric payoffs: for a straddle ``|S_T - K|`` near the
money, ``Y(Z)`` and ``Y(-Z)`` are positively correlated, so the variance per
unit cost can be *higher* than plain MC.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mclab.mc import rng
from mclab.mc.paths import Construction


def plain_mc(problem: Any, n_paths: int, seed: int, construction: Construction = "standard") -> np.ndarray:
    """Discounted payoffs of ``n_paths`` independent paths."""
    return problem.value(rng.pseudo_normals(n_paths, problem.dims, seed), construction)


def antithetic(problem: Any, n_paths: int, seed: int, construction: Construction = "standard") -> np.ndarray:
    """Pair averages ``(Y(Z) + Y(-Z)) / 2`` for ``n_paths / 2`` pairs."""
    z = rng.pseudo_normals(n_paths // 2, problem.dims, seed)
    return 0.5 * (problem.value(z, construction) + problem.value(-z, construction))
