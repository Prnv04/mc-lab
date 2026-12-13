"""Randomized quasi-Monte Carlo with scrambled Sobol points.

``R = SUB_BATCHES`` independent scramblings of ``n/R`` points each (a power of
two); the units are the per-scrambling means, so the error bars are valid. The
path construction matters: ``brownian_bridge`` and ``pca`` put most of the
variance in the first coordinates (low effective dimension), where Sobol
points are most uniform, and beat the ``standard`` construction.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mclab.mc import rng
from mclab.mc.paths import Construction
from mclab.vr.core import SUB_BATCHES, split_seeds


def qmc(problem: Any, n_paths: int, seed: int, construction: Construction = "brownian_bridge",
        n_scramble: int = SUB_BATCHES) -> np.ndarray:
    """Per-scrambling estimates (units); ``n_paths / n_scramble`` is rounded down to a power of 2."""
    per = 2 ** int(np.floor(np.log2(max(n_paths // n_scramble, 2))))
    return np.array([problem.value(rng.sobol_normals(per, problem.dims, s), construction).mean()
                     for s in split_seeds(seed, n_scramble)])
