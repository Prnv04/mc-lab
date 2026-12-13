"""Multilevel Monte Carlo (Giles 2008) and multilevel QMC for Heston.

Level ``l`` uses full-truncation Euler with ``n0 * M**l`` steps; the coarse path
of the pair uses the sums of ``M`` consecutive fine Brownian increments, so
``P_l - P_{l-1}`` has small variance. The adaptive algorithm:

1. sample ``N_init`` pairs on levels ``0..2``;
2. set ``N_l = ceil(2 eps^-2 sqrt(V_l / C_l) sum_k sqrt(V_k C_k))`` and top up;
3. if the estimated bias ``max(|m_L| / M, |m_{L-1}| / M^2) / (M - 1)`` exceeds
   ``eps / sqrt(2)``, add a level and repeat.

MLQMC replaces the samples on each level by ``R`` scrambled Sobol sets
(Brownian-bridge construction) and doubles the points on the level with the
largest variance reduction per unit cost until ``sum V_l <= eps^2 / 2``.

Payoffs (functions of the fine log-price path) are ``european_call`` and
``asian_call`` (average over the simulation grid, a continuous-average Asian in
the limit).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mclab.mc import rng
from mclab.mc.paths import HestonParams, brownian_increments, uniform_times
from mclab.vr.core import split_seeds

Payoff = Callable[[np.ndarray, float], np.ndarray]  # (log-price path incl. t=0, K) -> payoff
CHUNK = 2**13
MAX_CHUNK_VALUES = 2**22


def european_call(X: np.ndarray, K: float) -> np.ndarray:
    return np.maximum(np.exp(X[:, -1]) - K, 0.0)


def asian_call(X: np.ndarray, K: float) -> np.ndarray:
    S = np.exp(X)
    avg = 0.5 * (S[:, 1:] + S[:, :-1]).mean(axis=1)  # trapezoid time average
    return np.maximum(avg - K, 0.0)


def heston_euler(S0: float, r: float, p: HestonParams, dWv: np.ndarray, dWs: np.ndarray, h: float) -> np.ndarray:
    """Full-truncation Euler log-price path ``(n, steps + 1)`` from Brownian increments."""
    n, steps = dWv.shape
    X = np.empty((n, steps + 1))
    X[:, 0] = np.log(S0)
    v = np.full(n, p.v0)
    c = np.sqrt(1 - p.rho**2)
    for k in range(steps):
        vp = np.maximum(v, 0.0)
        sq = np.sqrt(vp)
        X[:, k + 1] = X[:, k] + (r - 0.5 * vp) * h + sq * (p.rho * dWv[:, k] + c * dWs[:, k])
        v = v + p.kappa * (p.theta - vp) * h + p.xi * sq * dWv[:, k]
    return X


@dataclass
class HestonMLMC:
    """Problem definition for (Q)MLMC on Heston."""

    S0: float = 100.0
    K: float = 100.0
    r: float = 0.0
    T: float = 1.0
    p: HestonParams = field(default_factory=lambda: HestonParams(0.0175, 1.5768, 0.0398, 0.5751, -0.5711))
    payoff: Payoff = european_call
    n0: int = 2
    M: int = 4

    def steps(self, level: int) -> int:
        return self.n0 * self.M**level

    def cost(self, level: int) -> float:
        """Euler steps per sample (fine plus coarse)."""
        return self.steps(level) * (1 + (1 / self.M if level > 0 else 0))

    def pair_from_normals(self, level: int, Z: np.ndarray, construction: str = "standard") -> np.ndarray:
        """``P_l - P_{l-1}`` (or ``P_0``) from normals of shape ``(n, 2 * steps(level))``."""
        nf = self.steps(level)
        hf = self.T / nf
        t = uniform_times(self.T, nf)
        dWv = brownian_increments(Z[:, :nf], t, construction)  # type: ignore[arg-type]
        dWs = brownian_increments(Z[:, nf:], t, construction)  # type: ignore[arg-type]
        disc = np.exp(-self.r * self.T)
        pf = disc * self.payoff(heston_euler(self.S0, self.r, self.p, dWv, dWs, hf), self.K)
        if level == 0:
            return pf
        n = Z.shape[0]
        dWv_c = dWv.reshape(n, nf // self.M, self.M).sum(axis=2)
        dWs_c = dWs.reshape(n, nf // self.M, self.M).sum(axis=2)
        pc = disc * self.payoff(heston_euler(self.S0, self.r, self.p, dWv_c, dWs_c, hf * self.M), self.K)
        return pf - pc

    def sample(self, level: int, n: int, seed: int) -> np.ndarray:
        dims = 2 * self.steps(level)
        chunk = max(256, min(CHUNK, MAX_CHUNK_VALUES // dims))  # cap the normals block at ~32 MB
        out = []
        for i, s in enumerate(split_seeds(seed, (n + chunk - 1) // chunk)):
            m = min(chunk, n - i * chunk)
            out.append(self.pair_from_normals(level, rng.pseudo_normals(m, dims, s)))
        return np.concatenate(out)


@dataclass
class MLMCResult:
    value: float
    stderr: float
    cost: float
    levels: list[dict[str, float]]


def weak_order(means: list[float], M: int, floor: float = 0.5) -> float:
    """Weak convergence order ``alpha`` from ``|m_l| ~ M^{-alpha l}`` (levels >= 1), at least ``floor``.

    Euler is weak order 1 for smooth problems, but the full-truncation scheme
    converges more slowly when the Feller condition fails, so the order is
    estimated from the data (Giles 2008) instead of assumed.
    """
    m = np.abs(np.asarray(means[1:], dtype=float))
    if len(m) < 2 or np.any(m <= 0):
        return 1.0
    slope = np.polyfit(np.arange(1, len(m) + 1), np.log(m) / np.log(M), 1)[0]
    return float(np.clip(-slope, floor, 2.0))


def _bias(means: list[float], M: int) -> float:
    """Giles' remaining-bias estimate ``max(|m_L|, |m_{L-1}| / M^a) / (M^a - 1)`` with estimated order ``a``."""
    if len(means) < 3:
        return np.inf
    a = weak_order(means, M)
    return max(abs(means[-1]), abs(means[-2]) / M**a) / (M**a - 1)


def mlmc(prob: HestonMLMC, eps: float, seed: int, n_init: int = 2000, max_levels: int = 8) -> MLMCResult:
    """Adaptive MLMC to root-mean-square accuracy ``eps``."""
    seeds = iter(split_seeds(seed, 10_000))
    L = 2
    sums = [[0.0, 0.0, 0] for _ in range(L + 1)]  # sum, sum of squares, count
    dN = [n_init] * (L + 1)
    while True:
        for lvl, add in enumerate(dN):
            if add > 0:
                y = prob.sample(lvl, add, next(seeds))
                sums[lvl][0] += y.sum()
                sums[lvl][1] += (y**2).sum()
                sums[lvl][2] += add
        N = np.array([s[2] for s in sums], dtype=float)
        m = np.array([s[0] for s in sums]) / N
        V = np.maximum(np.array([s[1] for s in sums]) / N - m**2, 1e-14)
        C = np.array([prob.cost(lvl) for lvl in range(len(sums))])
        target = np.ceil(2 / eps**2 * np.sqrt(V / C) * np.sum(np.sqrt(V * C)))
        dN = [int(max(0, t - n)) for t, n in zip(target, N, strict=True)]
        if any(dN):
            continue
        if _bias(list(m), prob.M) <= eps / np.sqrt(2) or len(sums) >= max_levels:
            break
        sums.append([0.0, 0.0, 0])
        V_new = V[-1] / prob.M**2  # weak-convergence-based initial guess for the new level
        C_new = prob.cost(len(sums) - 1)
        V_all, C_all = np.append(V, V_new), np.append(C, C_new)
        target = np.ceil(2 / eps**2 * np.sqrt(V_all / C_all) * np.sum(np.sqrt(V_all * C_all)))
        dN = [int(max(0, t - n)) for t, n in zip(target, np.append(N, 0), strict=True)]
        dN[-1] = max(dN[-1], 200)
    levels = [{"level": i, "N": int(N[i]), "mean": float(m[i]), "var": float(V[i]), "cost": float(C[i])}
              for i in range(len(N))]
    return MLMCResult(float(m.sum()), float(np.sqrt((V / N).sum())), float((N * C).sum()), levels)


def mlqmc(prob: HestonMLMC, eps: float, seed: int, n_scramble: int = 8, max_levels: int = 8) -> MLMCResult:
    """Multilevel randomized QMC (Giles and Waterhouse 2009) with Brownian-bridge construction."""
    seeds = iter(split_seeds(seed, 100_000))

    def level_est(lvl: int, npts: int) -> np.ndarray:
        dims = 2 * prob.steps(lvl)
        return np.array([prob.pair_from_normals(lvl, rng.sobol_normals(npts, dims, next(seeds)),
                                                "brownian_bridge").mean() for _ in range(n_scramble)])

    L = 2
    npts = [16] * (L + 1)
    ests = [level_est(lvl, npts[lvl]) for lvl in range(L + 1)]
    while True:
        V = np.array([e.var(ddof=1) / n_scramble for e in ests])  # variance of each level's estimator
        m = np.array([e.mean() for e in ests])
        C = np.array([prob.cost(lvl) * npts[lvl] * n_scramble for lvl in range(len(ests))])
        if V.sum() > eps**2 / 2:
            lvl = int(np.argmax(V / C))
            npts[lvl] *= 2
            ests[lvl] = level_est(lvl, npts[lvl])
            continue
        if _bias(list(m), prob.M) <= eps / np.sqrt(2) or len(ests) >= max_levels:
            break
        npts.append(16)
        ests.append(level_est(len(ests), 16))
    levels = [{"level": i, "N": npts[i] * n_scramble, "mean": float(m[i]), "var": float(V[i]),
               "cost": float(prob.cost(i))} for i in range(len(ests))]
    return MLMCResult(float(m.sum()), float(np.sqrt(V.sum())), float(C.sum()), levels)


def as_method(kind: str = "mlmc") -> Callable[..., tuple[float, float]]:
    """Adapter to the common ``(problem, n_paths, seed)`` signature: ``eps`` from ``problem``-level guess."""

    def method(problem: Any, n_paths: int, seed: int, eps: float | None = None) -> tuple[float, float]:
        prob = HestonMLMC(S0=problem.S0, K=problem.K, r=problem.r, T=problem.T, p=problem.p)
        e = eps if eps is not None else 4.0 / np.sqrt(n_paths)  # roughly the plain-MC error at n_paths
        res = (mlmc if kind == "mlmc" else mlqmc)(prob, e, seed)
        return res.value, res.stderr

    return method
