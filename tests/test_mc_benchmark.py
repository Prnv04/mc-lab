"""Performance target (PLAN.md Phase 1): 100,000 paths x 78 steps in under 0.5 s.

Times normal generation plus GBM path construction (best of 3 runs, so a busy
machine does not fail the test on a single slow run). Marked slow.
"""

import time

import numpy as np
import pytest

from mclab.mc import paths, rng
from mclab.models.intraday_seasonality import flat_weights

pytestmark = pytest.mark.slow
N, M, LIMIT = 100_000, 78, 0.5


def best_of(fn, k: int = 3) -> float:
    fn()  # warm-up: numba compilation / cache load is not part of the timed cost
    times = []
    for _ in range(k):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


@pytest.mark.parametrize("construction", ["standard", "brownian_bridge"])
def test_gbm_100k_by_78_under_half_a_second(construction: str) -> None:
    def run() -> np.ndarray:
        Z = rng.pseudo_normals(N, M, seed=0)
        return paths.gbm_paths(100.0, 0.0, 0.2, Z, 1 / 252, M, construction=construction)

    assert best_of(run) < LIMIT


def test_intraday_100k_by_78_under_half_a_second() -> None:
    w = flat_weights()

    def run() -> np.ndarray:
        return paths.intraday_paths(500.0, 0.01, w, rng.pseudo_normals(N, M, seed=0), 0, 5)

    assert best_of(run) < LIMIT
