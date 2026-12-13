"""Closed-form and semi-analytic reference prices used to test the simulators.

- Black-Scholes call/put/digital with Greeks (continuous dividend yield ``q``);
- geometric-average Asian call: discrete monitoring (exact for the MC grid) and
  the continuous Kemna-Vorst limit;
- continuously monitored down-and-out call (Reiner-Rubinstein) and the
  Broadie-Glasserman-Kou shift for discrete monitoring;
- Merton jump-diffusion call (Poisson series);
- Heston European call/put by the COS method (Fang-Oosterlee 2008), with a
  Gil-Pelaez integral as an independent cross-check;
- GBM tail probability ``P(S_T < K)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate
from scipy.special import gammaln, ndtr
from scipy.stats import norm

from mclab.mc.paths import HestonParams

BGK_BETA = 0.5825971579390106  # -zeta(1/2) / sqrt(2 pi)


# ------------------------------------------------------------- Black-Scholes
def _d1d2(S: float, K: float, T: float, r: float, q: float, sigma: float) -> tuple[float, float]:
    sq = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sq
    return d1, d1 - sq


def bs_price(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, kind: str = "call") -> float:
    """Black-Scholes price of a European call or put."""
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    if kind == "call":
        return S * np.exp(-q * T) * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)
    if kind == "put":
        return K * np.exp(-r * T) * ndtr(-d2) - S * np.exp(-q * T) * ndtr(-d1)
    raise ValueError(kind)


def bs_digital(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, cash: float = 1.0) -> float:
    """Cash-or-nothing digital call paying ``cash`` if ``S_T > K``."""
    _, d2 = _d1d2(S, K, T, r, q, sigma)
    return cash * np.exp(-r * T) * ndtr(d2)


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def bs_greeks(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, kind: str = "call") -> Greeks:
    """Black-Scholes Greeks (theta per year, vega and rho per unit change)."""
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    pdf = norm.pdf(d1)
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    gamma = dq * pdf / (S * sigma * np.sqrt(T))
    vega = S * dq * pdf * np.sqrt(T)
    if kind == "call":
        delta = dq * ndtr(d1)
        theta = -S * dq * pdf * sigma / (2 * np.sqrt(T)) - r * K * dr * ndtr(d2) + q * S * dq * ndtr(d1)
        rho = K * T * dr * ndtr(d2)
    else:
        delta = -dq * ndtr(-d1)
        theta = -S * dq * pdf * sigma / (2 * np.sqrt(T)) + r * K * dr * ndtr(-d2) - q * S * dq * ndtr(-d1)
        rho = -K * T * dr * ndtr(-d2)
    return Greeks(float(delta), float(gamma), float(vega), float(theta), float(rho))


# ---------------------------------------------------------------------- Asian
def geometric_asian_call(S: float, K: float, r: float, sigma: float, times: np.ndarray, q: float = 0.0) -> float:
    """Geometric-average Asian call averaged over ``S_{t_1}..S_{t_m}`` (exact for discrete monitoring)."""
    t = np.asarray(times, dtype=float)
    T = t[-1]
    m = len(t)
    a = np.log(S) + (r - q - 0.5 * sigma**2) * t.mean()
    b = sigma**2 * np.minimum.outer(t, t).sum() / m**2
    d1 = (a - np.log(K) + b) / np.sqrt(b)
    d2 = d1 - np.sqrt(b)
    return float(np.exp(-r * T) * (np.exp(a + 0.5 * b) * ndtr(d1) - K * ndtr(d2)))


def kemna_vorst_call(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """Continuous geometric-average Asian call (Kemna and Vorst 1990)."""
    sig_a = sigma / np.sqrt(3.0)
    b = 0.5 * (r - q - sigma**2 / 6.0)
    d1 = (np.log(S / K) + (b + 0.5 * sig_a**2) * T) / (sig_a * np.sqrt(T))
    d2 = d1 - sig_a * np.sqrt(T)
    return float(S * np.exp((b - r) * T) * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2))


# -------------------------------------------------------------------- barrier
def down_and_out_call(S: float, K: float, H: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """Continuously monitored down-and-out call, no rebate (Reiner and Rubinstein 1991)."""
    if S <= H:
        return 0.0
    sq = sigma * np.sqrt(T)
    lam = (r - q + 0.5 * sigma**2) / sigma**2
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    if H <= K:
        y = np.log(H**2 / (S * K)) / sq + lam * sq
        c_di = S * dq * (H / S) ** (2 * lam) * ndtr(y) - K * dr * (H / S) ** (2 * lam - 2) * ndtr(y - sq)
        return float(bs_price(S, K, T, r, sigma, q) - c_di)
    x1 = np.log(S / H) / sq + lam * sq
    y1 = np.log(H / S) / sq + lam * sq
    return float(S * dq * ndtr(x1) - K * dr * ndtr(x1 - sq)
                 - S * dq * (H / S) ** (2 * lam) * ndtr(y1) + K * dr * (H / S) ** (2 * lam - 2) * ndtr(y1 - sq))


def down_and_out_call_discrete(S: float, K: float, H: float, T: float, r: float, sigma: float,
                               n_monitor: int, q: float = 0.0) -> float:
    """Discrete monitoring via the Broadie-Glasserman-Kou barrier shift ``H e^{-beta sigma sqrt(dt)}``."""
    H_adj = H * np.exp(-BGK_BETA * sigma * np.sqrt(T / n_monitor))
    return down_and_out_call(S, K, H_adj, T, r, sigma, q)


# --------------------------------------------------------------------- Merton
def merton_call(S: float, K: float, T: float, r: float, sigma: float, lam: float, mu_j: float,
                sigma_j: float, q: float = 0.0, n_terms: int = 100) -> float:
    """Merton (1976) call as a Poisson mixture of Black-Scholes prices."""
    k = np.exp(mu_j + 0.5 * sigma_j**2) - 1
    lam_p = lam * (1 + k)
    total = 0.0
    for n in range(n_terms):
        w = np.exp(-lam_p * T + n * np.log(lam_p * T) - gammaln(n + 1)) if lam_p > 0 else float(n == 0)
        if n > 5 and w < 1e-16:
            break
        r_n = r - lam * k + n * np.log(1 + k) / T
        s_n = np.sqrt(sigma**2 + n * sigma_j**2 / T)
        total += w * bs_price(S, K, T, r_n, s_n, q)
    return float(total)


# --------------------------------------------------------------------- Heston
def heston_cf(u: np.ndarray, T: float, r: float, q: float, p: HestonParams) -> np.ndarray:
    """Characteristic function of ``ln(S_T / S_0)`` (Albrecher et al. stable form)."""
    u = np.asarray(u, dtype=complex)
    a = p.kappa - 1j * p.rho * p.xi * u
    d = np.sqrt(a**2 + p.xi**2 * (u**2 + 1j * u))
    g = (a - d) / (a + d)
    e = np.exp(-d * T)
    C = 1j * u * (r - q) * T + p.kappa * p.theta / p.xi**2 * ((a - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (a - d) / p.xi**2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * p.v0)


def _heston_cumulants(T: float, r: float, q: float, p: HestonParams) -> tuple[float, float]:
    lam, eta, rho, th, v0 = p.kappa, p.xi, p.rho, p.theta, p.v0
    e1 = np.exp(-lam * T)
    c1 = (r - q) * T + (1 - e1) * (th - v0) / (2 * lam) - 0.5 * th * T
    c2 = (1 / (8 * lam**3)) * (
        eta * T * lam * e1 * (v0 - th) * (8 * lam * rho - 4 * eta)
        + lam * rho * eta * (1 - e1) * (16 * th - 8 * v0)
        + 2 * th * lam * T * (-4 * lam * rho * eta + eta**2 + 4 * lam**2)
        + eta**2 * ((th - 2 * v0) * np.exp(-2 * lam * T) + th * (6 * e1 - 7) + 2 * v0)
        + 8 * lam**2 * (v0 - th) * (1 - e1)
    )
    return float(c1), float(abs(c2))


def heston_cos(S: float, K: float | np.ndarray, T: float, r: float, p: HestonParams, q: float = 0.0,
               kind: str = "call", N: int = 4096, L: float = 24.0) -> float | np.ndarray:
    """Heston European price by the COS method (puts priced directly, calls by parity)."""
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))
    c1, c2 = _heston_cumulants(T, r, q, p)
    a, b = c1 - L * np.sqrt(c2 + 1e-12), c1 + L * np.sqrt(c2 + 1e-12)
    k = np.arange(N)
    w = k * np.pi / (b - a)
    # payoff coefficients of a put on y = ln(S_T/K), integrated over [a, 0]
    c, d = a, 0.0
    chi = (np.cos(w * (d - a)) * np.exp(d) - np.cos(w * (c - a)) * np.exp(c)
           + w * np.sin(w * (d - a)) * np.exp(d) - w * np.sin(w * (c - a)) * np.exp(c)) / (1 + w**2)
    psi = np.empty(N)
    psi[0] = d - c
    psi[1:] = (np.sin(w[1:] * (d - a)) - np.sin(w[1:] * (c - a))) / w[1:]
    U = 2 / (b - a) * (-chi + psi)
    phi = heston_cf(w, T, r, q, p)
    x = np.log(S / K_arr)[:, None]
    terms = np.real(phi[None, :] * np.exp(1j * w[None, :] * (x - a))) * U[None, :]
    terms[:, 0] *= 0.5
    put = K_arr * np.exp(-r * T) * terms.sum(axis=1)
    if kind == "put":
        out = put
    elif kind == "call":
        out = put + S * np.exp(-q * T) - K_arr * np.exp(-r * T)
    else:
        raise ValueError(kind)
    return float(out[0]) if np.ndim(K) == 0 else out


def heston_integral(S: float, K: float, T: float, r: float, p: HestonParams, q: float = 0.0) -> float:
    """Heston call by the Gil-Pelaez inversion (adaptive quadrature); slow, for cross-checks."""
    lk = np.log(K / S)

    def p_j(j: int) -> float:
        def f(u: float) -> float:
            if j == 1:
                val = heston_cf(u - 1j, T, r, q, p) / heston_cf(-1j, T, r, q, p)
            else:
                val = heston_cf(u, T, r, q, p)
            return float(np.real(np.exp(-1j * u * lk) * val / (1j * u)))

        return 0.5 + integrate.quad(f, 1e-10, 500, limit=1000, epsabs=1e-12, epsrel=1e-12)[0] / np.pi

    return float(S * np.exp(-q * T) * p_j(1) - K * np.exp(-r * T) * p_j(2))


# ------------------------------------------------------------------ GBM tail
def gbm_tail_prob(S: float, K: float, T: float, mu: float, sigma: float, q: float = 0.0) -> float:
    """``P(S_T < K)`` for ``dS/S = (mu - q) dt + sigma dW``."""
    z = (np.log(K / S) - (mu - q - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return float(ndtr(z))


# ------------------------------------------------------------ American put
def american_put_binomial(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0,
                          n_steps: int = 10_000, exercise_dates: int | None = None) -> float:
    """American put on a Cox-Ross-Rubinstein tree (reference for LSMC).

    With ``exercise_dates = m`` the put is Bermudan: exercise only at ``T k/m``
    (``n_steps`` is rounded up to a multiple of ``m``).
    """
    every = 1
    if exercise_dates is not None:
        every = int(np.ceil(n_steps / exercise_dates))
        n_steps = every * exercise_dates
    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    disc = np.exp(-r * dt)
    p = (np.exp((r - q) * dt) - d) / (u - d)
    j = np.arange(n_steps + 1)
    prices = S * u ** (n_steps - 2 * j)
    v = np.maximum(K - prices, 0.0)
    for i in range(n_steps - 1, -1, -1):
        prices = prices[: i + 1] * d  # S u^(i - 2j) from S u^(i+1 - 2j)
        cont = disc * (p * v[: i + 1] + (1 - p) * v[1 : i + 2])
        v = np.maximum(cont, K - prices) if (i % every == 0 and i > 0) or every == 1 else cont
    return float(v[0])


def implied_vol(price: float, S: float, K: float, T: float, r: float, q: float = 0.0, kind: str = "call",
                lo: float = 1e-4, hi: float = 5.0) -> float:
    """Black-Scholes implied volatility by Brent's method (nan if the price is outside the no-arbitrage range)."""
    from scipy.optimize import brentq

    f = lambda s: bs_price(S, K, T, r, s, q, kind) - price  # noqa: E731
    if f(lo) * f(hi) > 0:
        return float("nan")
    return float(brentq(f, lo, hi, xtol=1e-10))
