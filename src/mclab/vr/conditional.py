"""Conditional Monte Carlo (Rao-Blackwellization).

Heston (Willard 1997; Romano and Touzi 1997): given the variance path,
``ln S_T`` is normal, so the call price conditional on the path is a
Black-Scholes price with

- effective spot ``S0 exp(rho/xi (v_T - v0 - kappa theta T + kappa I) - rho^2 I / 2)``,
- effective volatility ``sqrt((1 - rho^2) I / T)``,

where ``I = int_0^T v dt`` (trapezoid on the QE grid, the same rule the QE
scheme uses for the log price). Only the variance normals are simulated.

Continuous barrier under GBM: weight each discretely simulated path by the
Brownian-bridge probability of not crossing the barrier between grid dates;
this estimates the continuously monitored price without monitoring bias.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mclab.mc import analytic as an
from mclab.mc import rng
from mclab.mc.paths import heston_paths


def heston_conditional(problem: Any, n_paths: int, seed: int, Zv: np.ndarray | None = None) -> np.ndarray:
    """Conditional Black-Scholes prices given simulated variance paths (units); ``Zv`` overrides the variance shocks."""
    m, p, T = problem.m, problem.p, problem.T
    Zv = rng.pseudo_normals(n_paths, m, seed) if Zv is None else Zv
    Z = np.concatenate([Zv, np.zeros_like(Zv)], axis=1)  # price normals unused
    _, V = heston_paths(problem.S0, problem.r, p, Z, problem.times, return_variance=True)
    dt = T / m
    I = dt * (0.5 * V[:, 0] + V[:, 1:-1].sum(axis=1) + 0.5 * V[:, -1])  # noqa: E741
    int_sqrt_v_dw = (V[:, -1] - p.v0 - p.kappa * p.theta * T + p.kappa * I) / p.xi
    s_eff = problem.S0 * np.exp(p.rho * int_sqrt_v_dw - 0.5 * p.rho**2 * I)
    vol_eff = np.sqrt(np.maximum((1 - p.rho**2) * I / T, 1e-16))
    return an.bs_price(s_eff, problem.K, T, problem.r, vol_eff)


def bridge_survival(S: np.ndarray, H: float, sigma: float, dt: float) -> np.ndarray:
    """Probability that a GBM path stays above ``H`` between consecutive grid points."""
    x = np.log(S / H)
    ok = (x[:, :-1] > 0) & (x[:, 1:] > 0)
    return np.where(ok, 1 - np.exp(-2 * x[:, :-1] * x[:, 1:] / (sigma**2 * dt)), 0.0).prod(axis=1)


def barrier_continuous(problem: Any, n_paths: int, seed: int) -> np.ndarray:
    """Continuously monitored down-and-out call via bridge survival weights (units)."""
    S = problem.paths(rng.pseudo_normals(n_paths, problem.dims, seed))
    w = bridge_survival(S, problem.H, problem.sigma, problem.T / problem.m)
    return problem.disc * w * np.maximum(S[:, -1] - problem.K, 0.0)


def barrier_continuous_exact(problem: Any) -> float:
    return an.down_and_out_call(problem.S0, problem.K, problem.H, problem.T, problem.r, problem.sigma, problem.q)
