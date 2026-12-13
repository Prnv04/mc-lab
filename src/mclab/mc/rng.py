"""One interface for the standard normals that drive every simulation.

All generators return an array of shape ``(n_paths, n_dims)`` of standard
normals, obtained by the inverse CDF where uniforms are involved, so that a
variance-reduction method can control the inputs of any path generator:

- ``pseudo``: PCG64 with a seed;
- ``sobol``: scrambled Sobol (randomized QMC), ``n_paths`` a power of 2;
- ``antithetic``: pseudo-random pairs ``(Z, -Z)`` (rows ``i`` and ``i + n/2``).

``rqmc_normals`` returns ``R`` independent scramblings for valid error bars.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

Kind = Literal["pseudo", "sobol", "antithetic"]
_EPS = 1e-12


def generator(seed: int | np.random.SeedSequence | None) -> np.random.Generator:
    """A PCG64 generator."""
    return np.random.Generator(np.random.PCG64(seed))


def uniforms_to_normals(u: np.ndarray) -> np.ndarray:
    """Inverse standard normal CDF, with uniforms clipped away from 0 and 1."""
    return ndtri(np.clip(u, _EPS, 1.0 - _EPS))


def pseudo_normals(n_paths: int, n_dims: int, seed: int | None = None) -> np.ndarray:
    """Pseudo-random standard normals (PCG64)."""
    return generator(seed).standard_normal((n_paths, n_dims))


def antithetic_normals(n_paths: int, n_dims: int, seed: int | None = None) -> np.ndarray:
    """``n_paths`` normals made of ``n_paths/2`` draws ``Z`` followed by ``-Z``."""
    if n_paths % 2:
        raise ValueError("antithetic sampling needs an even number of paths")
    z = pseudo_normals(n_paths // 2, n_dims, seed)
    return np.concatenate([z, -z], axis=0)


def sobol_normals(n_paths: int, n_dims: int, seed: int | None = None) -> np.ndarray:
    """One scrambled Sobol point set mapped to normals; ``n_paths`` must be ``2**m``."""
    m = int(np.log2(n_paths))
    if 2**m != n_paths:
        raise ValueError("Sobol sampling needs n_paths = 2**m")
    eng = qmc.Sobol(d=n_dims, scramble=True, rng=generator(seed))
    return uniforms_to_normals(eng.random_base2(m))


def rqmc_normals(n_paths: int, n_dims: int, n_rep: int, seed: int | None = None) -> np.ndarray:
    """``n_rep`` independent scramblings, shape ``(n_rep, n_paths, n_dims)``."""
    seeds = np.random.SeedSequence(seed).spawn(n_rep)
    return np.stack([sobol_normals(n_paths, n_dims, s.generate_state(1)[0]) for s in seeds])


def normals(n_paths: int, n_dims: int, kind: Kind = "pseudo", seed: int | None = None) -> np.ndarray:
    """Standard normals of shape ``(n_paths, n_dims)`` from the chosen generator."""
    if kind == "pseudo":
        return pseudo_normals(n_paths, n_dims, seed)
    if kind == "sobol":
        return sobol_normals(n_paths, n_dims, seed)
    if kind == "antithetic":
        return antithetic_normals(n_paths, n_dims, seed)
    raise ValueError(f"unknown kind {kind!r}")
