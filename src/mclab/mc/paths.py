"""Vectorized path generators that take the standard normals as input.

Every generator accepts ``Z`` (from :mod:`mclab.mc.rng`) so that variance
reduction methods (antithetic, QMC, stratification, CRN, ...) can control the
randomness. Price paths are returned with shape ``(n_paths, n_steps + 1)``,
column 0 being the initial price.

Brownian path construction (``standard``, ``brownian_bridge``, ``pca``) maps the
normals to Brownian increments on an arbitrary time grid; the choice matters
for QMC because it concentrates the variance in the first dimensions.

Normal layouts (``m`` = number of time steps):

- GBM: ``m`` columns;
- GARCH: ``m`` columns (innovations through the inverse CDF);
- Heston: ``2m`` columns (``[:, :m]`` variance, ``[:, m:]`` price);
- Merton jumps: ``3m`` (diffusion, jump count, jump size); Bates: ``4m``;
- intraday: ``m`` columns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np
from numba import njit, prange
from scipy import stats
from scipy.special import ndtr

Construction = Literal["standard", "brownian_bridge", "pca"]


# ------------------------------------------------------------------ time grids
def uniform_times(T: float, n_steps: int) -> np.ndarray:
    """Times ``t_1 .. t_m`` of an equally spaced grid on ``(0, T]``."""
    return np.linspace(T / n_steps, T, n_steps)


def _as_times(times: np.ndarray | float, n_steps: int | None) -> np.ndarray:
    if np.ndim(times) == 0:
        if n_steps is None:
            raise ValueError("give n_steps with a scalar horizon")
        return uniform_times(float(times), n_steps)
    t = np.asarray(times, dtype=float)
    if np.any(np.diff(np.concatenate([[0.0], t])) <= 0):
        raise ValueError("times must be positive and increasing")
    return t


# -------------------------------------------------------- path constructions
def bridge_plan(times: np.ndarray) -> list[tuple[int, int, int, float, float, float]]:
    """Brownian-bridge order: ``(index, left, right, w_left, w_right, sd)`` in BFS order.

    Indices refer to ``t = [0, t_1, ..., t_m]``. The first entry builds the
    terminal value from ``W(0) = 0``; later entries bisect intervals.
    """
    t = np.concatenate([[0.0], times])
    m = len(times)
    plan = [(m, 0, 0, 0.0, 0.0, float(np.sqrt(t[m])))]
    queue = [(0, m)]
    while queue:
        nxt = []
        for left, right in queue:
            if right - left < 2:
                continue
            mid = (left + right) // 2
            span = t[right] - t[left]
            wl = (t[right] - t[mid]) / span
            wr = (t[mid] - t[left]) / span
            sd = float(np.sqrt((t[mid] - t[left]) * (t[right] - t[mid]) / span))
            plan.append((mid, left, right, wl, wr, sd))
            nxt += [(left, mid), (mid, right)]
        queue = nxt
    return plan


def pca_matrix(times: np.ndarray) -> np.ndarray:
    """``A`` with ``W = Z @ A.T`` and columns ordered by decreasing eigenvalue."""
    cov = np.minimum.outer(times, times)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    return vecs[:, order] * np.sqrt(np.clip(vals[order], 0.0, None))


def brownian_increments(Z: np.ndarray, times: np.ndarray, construction: Construction = "standard") -> np.ndarray:
    """Map normals ``(n, m)`` to Brownian increments ``(n, m)`` on the grid ``times``."""
    n, m = Z.shape
    if m != len(times):
        raise ValueError(f"Z has {m} columns but the grid has {len(times)} times")
    dt = np.diff(np.concatenate([[0.0], times]))
    if construction == "standard":
        return Z * np.sqrt(dt)
    if construction == "brownian_bridge":
        plan = bridge_plan(times)
        cols = [np.array(c) for c in zip(*plan, strict=True)]
        return _bridge_kernel(np.ascontiguousarray(Z, dtype=np.float64), cols[0].astype(np.int64),
                              cols[1].astype(np.int64), cols[2].astype(np.int64),
                              cols[3].astype(np.float64), cols[4].astype(np.float64), cols[5].astype(np.float64))
    if construction == "pca":
        W = Z @ pca_matrix(times).T
        return np.diff(W, axis=1, prepend=0.0)
    raise ValueError(f"unknown construction {construction!r}")


@njit(parallel=True, cache=False)  # disk cache races between processes on exFAT
def _bridge_kernel(Z, idx, left, right, wl, wr, sd):  # pragma: no cover - compiled
    """Brownian-bridge increments, one path per parallel iteration."""
    n, m = Z.shape
    out = np.empty((n, m))
    for p in prange(n):
        W = np.zeros(m + 1)
        for k in range(m):
            v = sd[k] * Z[p, k]
            if k > 0:
                v += wl[k] * W[left[k]] + wr[k] * W[right[k]]
            W[idx[k]] = v
        for j in range(m):
            out[p, j] = W[j + 1] - W[j]
    return out


@njit(parallel=True, cache=False)  # disk cache races between processes on exFAT
def _exp_cumsum(S0, a, c, X):  # pragma: no cover - compiled
    """Prices ``S0 * exp(cumsum(a_k + c_k X[:, k]))`` with ``S0`` in column 0, fused in one pass."""
    n, m = X.shape
    S = np.empty((n, m + 1))
    x0 = np.log(S0)
    for p in prange(n):
        x = x0
        S[p, 0] = S0
        for k in range(m):
            x += a[k] + c[k] * X[p, k]
            S[p, k + 1] = np.exp(x)
    return S


def _prepend(S0: float, S: np.ndarray) -> np.ndarray:
    return np.concatenate([np.full((S.shape[0], 1), S0), S], axis=1)


# ------------------------------------------------------------------------ GBM
def gbm_paths(S0: float, mu: float, sigma: float, Z: np.ndarray, times: np.ndarray | float,
              n_steps: int | None = None, q: float = 0.0,
              construction: Construction = "standard") -> np.ndarray:
    """Exact log-Euler GBM: ``dS/S = (mu - q) dt + sigma dW``."""
    t = _as_times(times, n_steps)
    dt = np.diff(np.concatenate([[0.0], t]))
    a = (mu - q - 0.5 * sigma**2) * dt
    if construction == "standard":  # fuse dW = sqrt(dt) Z into the kernel
        return _exp_cumsum(float(S0), a, sigma * np.sqrt(dt), np.ascontiguousarray(Z, dtype=np.float64))
    dW = brownian_increments(Z, t, construction)
    return _exp_cumsum(float(S0), a, np.full(len(t), float(sigma)), np.ascontiguousarray(dW))


# ---------------------------------------------------------------------- GARCH
@dataclass
class GarchParams:
    """GJR-GARCH(1,1) for per-period log returns (decimals, not percent).

    ``h_{t+1} = omega + (alpha + gamma * 1[eps_t < 0]) eps_t^2 + beta h_t``; ``gamma = 0`` is GARCH(1,1).
    ``dist``: ``normal``, ``t`` (unit-variance Student-t, ``nu`` > 2) or ``fhs``
    (filtered historical simulation from standardized ``residuals``).
    """

    mu: float
    omega: float
    alpha: float
    beta: float
    gamma: float = 0.0
    dist: Literal["normal", "t", "fhs"] = "normal"
    nu: float = 8.0
    residuals: np.ndarray | None = field(default=None, repr=False)

    def persistence(self) -> float:
        return self.alpha + self.beta + 0.5 * self.gamma

    def unconditional_variance(self) -> float:
        return self.omega / (1.0 - self.persistence())


@lru_cache(maxsize=16)
def _t_table(nu: float) -> tuple[np.ndarray, np.ndarray]:
    """Grid of the map ``z -> F_t^{-1}(Phi(z))`` for fast, accurate interpolation (|z| <= 9)."""
    z = np.linspace(-9.0, 9.0, 72_001)
    lower = stats.t.ppf(ndtr(-np.abs(z)), nu)  # lower tail only: no rounding of Phi(z) to 1
    return z, -np.sign(z) * lower


def garch_innovations(Z: np.ndarray, p: GarchParams) -> np.ndarray:
    """Unit-variance innovations from normals via the inverse CDF (keeps VR control)."""
    if p.dist == "normal":
        return Z
    if p.dist == "t":
        zg, tg = _t_table(float(p.nu))
        e = np.interp(Z, zg, tg)
        far = np.abs(Z) > zg[-1]
        if far.any():  # outside the table: exact inverse CDF
            e[far] = -np.sign(Z[far]) * stats.t.ppf(ndtr(-np.abs(Z[far])), p.nu)
        return e * np.sqrt((p.nu - 2.0) / p.nu)
    u = ndtr(Z)
    if p.dist == "fhs":
        if p.residuals is None or len(p.residuals) < 10:
            raise ValueError("FHS needs standardized residuals")
        r = np.sort((p.residuals - p.residuals.mean()) / p.residuals.std())
        idx = np.minimum((u * len(r)).astype(np.int64), len(r) - 1)
        return r[idx]
    raise ValueError(f"unknown dist {p.dist!r}")


def garch_paths(S0: float, p: GarchParams, h0: float, Z: np.ndarray,
                return_variance: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Simulate prices (and optionally the conditional variances ``h``) under GJR-GARCH."""
    n, m = Z.shape
    e = garch_innovations(Z, p)
    h = np.empty((n, m + 1))
    h[:, 0] = h0
    r = np.empty((n, m))
    for k in range(m):
        eps = np.sqrt(h[:, k]) * e[:, k]
        r[:, k] = p.mu + eps
        h[:, k + 1] = p.omega + (p.alpha + p.gamma * (eps < 0)) * eps**2 + p.beta * h[:, k]
    S = _prepend(S0, S0 * np.exp(np.cumsum(r, axis=1)))
    return (S, h) if return_variance else S


# --------------------------------------------------------------------- Heston
@dataclass
class HestonParams:
    """Heston: ``dv = kappa (theta - v) dt + xi sqrt(v) dW_v``, ``corr(dW_v, dW_S) = rho``."""

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def feller(self) -> bool:
        return 2 * self.kappa * self.theta > self.xi**2


def heston_paths(S0: float, r: float, p: HestonParams, Z: np.ndarray, times: np.ndarray | float,
                 n_steps: int | None = None, q: float = 0.0, scheme: Literal["qe", "euler"] = "qe",
                 return_variance: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Heston paths by Andersen's QE scheme (with martingale correction) or full-truncation Euler."""
    t = _as_times(times, n_steps)
    dts = np.diff(np.concatenate([[0.0], t]))
    n, cols = Z.shape
    m = len(t)
    if cols != 2 * m:
        raise ValueError(f"Heston needs 2*m = {2 * m} normal columns, got {cols}")
    Zv, Zs = Z[:, :m], Z[:, m:]
    v = np.full(n, p.v0)
    x = np.full(n, np.log(S0))
    V = np.empty((n, m + 1))
    V[:, 0] = v
    X = np.empty((n, m))
    for k, dt in enumerate(dts):
        if scheme == "euler":
            vp = np.maximum(v, 0.0)
            sq = np.sqrt(vp * dt)
            x = x + (r - q - 0.5 * vp) * dt + sq * (p.rho * Zv[:, k] + np.sqrt(1 - p.rho**2) * Zs[:, k])
            v = v + p.kappa * (p.theta - vp) * dt + p.xi * sq * Zv[:, k]
        else:
            x, v = _qe_step(x, v, dt, r - q, p, Zv[:, k], Zs[:, k])
        V[:, k + 1] = v
        X[:, k] = x
    S = _prepend(S0, np.exp(X))
    return (S, np.maximum(V, 0.0)) if return_variance else S


def _qe_step(x: np.ndarray, v: np.ndarray, dt: float, drift: float, p: HestonParams,
             zv: np.ndarray, zs: np.ndarray, psi_c: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """One Andersen (2008) QE step with central discretization and martingale correction."""
    ek = np.exp(-p.kappa * dt)
    mean = p.theta + (v - p.theta) * ek
    s2 = v * p.xi**2 * ek * (1 - ek) / p.kappa + p.theta * p.xi**2 * (1 - ek) ** 2 / (2 * p.kappa)
    psi = s2 / mean**2
    g1 = g2 = 0.5
    k1 = g1 * dt * (p.kappa * p.rho / p.xi - 0.5) - p.rho / p.xi
    k2 = g2 * dt * (p.kappa * p.rho / p.xi - 0.5) + p.rho / p.xi
    k3 = g1 * dt * (1 - p.rho**2)
    k4 = g2 * dt * (1 - p.rho**2)
    A = k2 + 0.5 * k4

    quad = psi <= psi_c
    v_new = np.empty_like(v)
    log_m = np.empty_like(v)
    # quadratic branch
    ip = 1.0 / psi[quad]
    b2 = 2 * ip - 1 + np.sqrt(2 * ip) * np.sqrt(2 * ip - 1)
    a = mean[quad] / (1 + b2)
    v_new[quad] = a * (np.sqrt(b2) + zv[quad]) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        log_m[quad] = A * b2 * a / (1 - 2 * A * a) - 0.5 * np.log(1 - 2 * A * a)
    # exponential branch
    ex = ~quad
    pe = (psi[ex] - 1) / (psi[ex] + 1)
    beta = (1 - pe) / mean[ex]
    u = ndtr(zv[ex])
    with np.errstate(divide="ignore"):
        v_new[ex] = np.where(u <= pe, 0.0, np.log((1 - pe) / np.maximum(1 - u, 1e-300)) / beta)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_m[ex] = np.log(pe + beta * (1 - pe) / (beta - A))
    # martingale correction; fall back to the plain K0 where the moment does not exist
    k0_plain = -p.rho * p.kappa * p.theta / p.xi * dt
    k0 = np.where(np.isfinite(log_m), -log_m - (k1 + 0.5 * k3) * v, k0_plain)
    x_new = x + drift * dt + k0 + k1 * v + k2 * v_new + np.sqrt(np.maximum(k3 * v + k4 * v_new, 0.0)) * zs
    return x_new, v_new


# ---------------------------------------------------------------------- jumps
@dataclass
class JumpParams:
    """Compound Poisson log-normal jumps: intensity ``lam``, log-jump ``N(mu_j, sigma_j^2)``."""

    lam: float
    mu_j: float
    sigma_j: float

    def mean_jump(self) -> float:
        """``k = E[e^J] - 1`` (drift compensator)."""
        return float(np.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1)


def jump_increments(zn: np.ndarray, zj: np.ndarray, dts: np.ndarray, j: JumpParams) -> np.ndarray:
    """Sum of log-jumps per step: counts by inverse Poisson CDF, sizes ``N mu + sqrt(N) sigma z``."""
    counts = stats.poisson.ppf(ndtr(zn), j.lam * dts[None, :])
    counts = np.nan_to_num(counts, nan=0.0)
    return counts * j.mu_j + np.sqrt(counts) * j.sigma_j * zj


def merton_paths(S0: float, mu: float, sigma: float, j: JumpParams, Z: np.ndarray,
                 times: np.ndarray | float, n_steps: int | None = None, q: float = 0.0,
                 construction: Construction = "standard") -> np.ndarray:
    """Merton jump-diffusion; the drift is compensated so ``E[S_T] = S0 e^{(mu-q)T}``."""
    t = _as_times(times, n_steps)
    m = len(t)
    dts = np.diff(np.concatenate([[0.0], t]))
    dW = brownian_increments(Z[:, :m], t, construction)
    J = jump_increments(Z[:, m:2 * m], Z[:, 2 * m:3 * m], dts, j)
    inc = (mu - q - j.lam * j.mean_jump() - 0.5 * sigma**2) * dts + sigma * dW + J
    return _prepend(S0, S0 * np.exp(np.cumsum(inc, axis=1)))


def bates_paths(S0: float, r: float, p: HestonParams, j: JumpParams, Z: np.ndarray,
                times: np.ndarray | float, n_steps: int | None = None, q: float = 0.0) -> np.ndarray:
    """Bates = Heston (QE) + compensated log-normal jumps; ``Z`` has ``4m`` columns."""
    t = _as_times(times, n_steps)
    m = len(t)
    dts = np.diff(np.concatenate([[0.0], t]))
    S = heston_paths(S0, r - j.lam * j.mean_jump(), p, Z[:, :2 * m], t, q=q)
    J = np.cumsum(jump_increments(Z[:, 2 * m:3 * m], Z[:, 3 * m:4 * m], dts, j), axis=1)
    S[:, 1:] *= np.exp(J)
    return S


# ------------------------------------------------------------------- intraday
def step_variance_weights(minute_weights: np.ndarray, start_minute: int, step: int) -> np.ndarray:
    """Variance weights of the remaining session, summed into steps of ``step`` minutes."""
    w = np.asarray(minute_weights, dtype=float)[start_minute:]
    n_steps = int(np.ceil(len(w) / step))
    padded = np.concatenate([w, np.zeros(n_steps * step - len(w))])
    return padded.reshape(n_steps, step).sum(axis=1)


def intraday_paths(S0: float, sigma_day: float, minute_weights: np.ndarray, Z: np.ndarray,
                   start_minute: int = 0, step: int = 5) -> np.ndarray:
    """Zero-drift intraday paths with ``sigma_t = sigma_day * s(minute)``.

    ``minute_weights`` (length 390 for a full session) sum to 1, so the session
    variance equals ``sigma_day**2``. Each step is ``-var/2 + sqrt(var) Z`` in
    log space, so the price is a martingale.
    """
    var = sigma_day**2 * step_variance_weights(minute_weights, start_minute, step)
    if Z.shape[1] != len(var):
        raise ValueError(f"Z needs {len(var)} columns for the remaining session")
    return _exp_cumsum(float(S0), -0.5 * var, np.sqrt(var), np.ascontiguousarray(Z, dtype=np.float64))
