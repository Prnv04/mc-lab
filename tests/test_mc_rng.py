"""Tests for the random-number interface."""

import numpy as np
import pytest
from scipy import stats

from mclab.mc import rng


@pytest.mark.parametrize("kind", ["pseudo", "sobol", "antithetic"])
def test_shape_and_moments(kind: str) -> None:
    z = rng.normals(2**14, 5, kind, seed=1)
    assert z.shape == (2**14, 5)
    assert np.all(np.isfinite(z))
    assert np.abs(z.mean(axis=0)).max() < 0.03
    assert np.abs(z.std(axis=0) - 1).max() < 0.03


def test_seed_reproducible_and_distinct() -> None:
    assert np.array_equal(rng.normals(64, 3, "pseudo", 7), rng.normals(64, 3, "pseudo", 7))
    assert not np.array_equal(rng.normals(64, 3, "sobol", 7), rng.normals(64, 3, "sobol", 8))


def test_antithetic_pairs() -> None:
    z = rng.antithetic_normals(10, 4, seed=0)
    assert np.allclose(z[:5], -z[5:])
    with pytest.raises(ValueError):
        rng.antithetic_normals(9, 4)


def test_sobol_requires_power_of_two() -> None:
    with pytest.raises(ValueError):
        rng.sobol_normals(1000, 2)


def test_sobol_is_normal_and_more_uniform_than_pseudo() -> None:
    z = rng.sobol_normals(2**12, 2, seed=3)
    assert stats.kstest(z[:, 0], "norm").pvalue > 0.01
    # QMC integrates E[Z] = 0 much more accurately than pseudo-random sampling.
    errs_q = [abs(rng.sobol_normals(2**12, 1, s).mean()) for s in range(20)]
    errs_p = [abs(rng.pseudo_normals(2**12, 1, s).mean()) for s in range(20)]
    assert np.mean(errs_q) < 0.2 * np.mean(errs_p)


def test_rqmc_replicates_independent() -> None:
    r = rng.rqmc_normals(256, 3, 4, seed=0)
    assert r.shape == (4, 256, 3)
    assert not np.allclose(r[0], r[1])
