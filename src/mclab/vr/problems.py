"""Test estimators with exact (or cached high-precision) answers.

Every problem maps a block of standard normals ``Z`` (shape ``(n, dims)``) to
discounted payoffs, so any variance-reduction method can drive it:

- ``GBMProblem``: European call/put, digital, geometric and arithmetic Asian,
  discrete down-and-out barrier, under exact GBM on a monitoring grid;
- ``TailProblem``: ``P(S_T < level)`` under GBM;
- ``HestonProblem``: European call under Heston (QE), exact by COS;
- ``AmericanPutProblem``: Bermudan/American put under GBM (binomial reference).

Exact values come from :mod:`mclab.mc.analytic`; the arithmetic Asian and the
discrete barrier use references from :mod:`mclab.vr.reference` (cached).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from mclab.mc import analytic as an
from mclab.mc import payoffs as po
from mclab.mc.paths import Construction, HestonParams, gbm_paths, heston_paths, uniform_times


@dataclass
class GBMProblem:
    """Option on GBM ``S`` monitored at ``m`` equally spaced dates up to ``T``."""

    name: str
    kind: str  # call, put, digital, asian_geo, asian_arith, barrier_do
    K: float
    S0: float = 100.0
    r: float = 0.05
    sigma: float = 0.2
    T: float = 1.0
    m: int = 1
    H: float | None = None
    q: float = 0.0

    @property
    def dims(self) -> int:
        return self.m

    @property
    def times(self) -> np.ndarray:
        return uniform_times(self.T, self.m)

    @property
    def disc(self) -> float:
        return float(np.exp(-self.r * self.T))

    def paths(self, Z: np.ndarray, construction: Construction = "standard") -> np.ndarray:
        return gbm_paths(self.S0, self.r, self.sigma, Z, self.times, q=self.q, construction=construction)

    def payoff(self, S: np.ndarray) -> np.ndarray:
        k = self.kind
        if k == "call":
            y = po.call(S, self.K)
        elif k == "put":
            y = po.put(S, self.K)
        elif k == "digital":
            y = po.digital_call(S, self.K)
        elif k == "asian_geo":
            y = po.asian_geometric_call(S, self.K)
        elif k == "asian_arith":
            y = po.asian_arithmetic_call(S, self.K)
        elif k == "barrier_do":
            assert self.H is not None
            y = po.down_and_out_call(S, self.K, self.H)
        else:
            raise ValueError(k)
        return self.disc * y

    def value(self, Z: np.ndarray, construction: Construction = "standard") -> np.ndarray:
        return self.payoff(self.paths(Z, construction))

    @cached_property
    def exact(self) -> float:
        a = (self.S0, self.K, self.T, self.r, self.sigma)
        if self.kind in ("call", "put"):
            return an.bs_price(*a, q=self.q, kind=self.kind)
        if self.kind == "digital":
            return an.bs_digital(*a, q=self.q)
        if self.kind == "asian_geo":
            return an.geometric_asian_call(self.S0, self.K, self.r, self.sigma, self.times, self.q)
        from mclab.vr.reference import reference_value

        return reference_value(self)

    def controls(self, S: np.ndarray, Z: np.ndarray) -> dict[str, tuple[np.ndarray, float]]:
        """Control variates ``name -> (samples, known mean)`` computed on the same paths."""
        out = {"ST": (self.disc * S[:, -1], self.S0 * np.exp(-self.q * self.T))}
        if self.kind == "asian_arith":
            geo = GBMProblem("geo", "asian_geo", self.K, self.S0, self.r, self.sigma, self.T, self.m, q=self.q)
            out["geo_asian"] = (geo.payoff(S), geo.exact)
        if self.m > 1 and self.kind in ("call", "digital", "barrier_do", "asian_arith"):
            out["delta_hedge"] = (self.delta_hedge(S), 0.0)
        return out

    def delta_hedge(self, S: np.ndarray) -> np.ndarray:
        """Clewlow-Carverhill martingale control: discounted gains of a Black-Scholes delta hedge (mean 0)."""
        t = np.concatenate([[0.0], self.times])
        dt = np.diff(t)
        tau = self.T - t[:-1]
        d1 = (np.log(S[:, :-1] / self.K) + (self.r - self.q + 0.5 * self.sigma**2) * tau) / (self.sigma * np.sqrt(tau))
        from scipy.special import ndtr

        delta = np.exp(-self.q * tau) * ndtr(d1)
        # E[S_{k+1} | S_k] = S_k e^{(r-q) dt}, so each term has conditional mean 0.
        gains = delta * (S[:, 1:] - S[:, :-1] * np.exp((self.r - self.q) * dt))
        return (gains * np.exp(-self.r * t[1:])).sum(axis=1)


@dataclass
class TailProblem:
    """``P(S_T < level * S0)`` under GBM with drift ``mu`` (one step, exact)."""

    name: str
    level: float = 0.7
    S0: float = 100.0
    mu: float = 0.0
    sigma: float = 0.6
    T: float = 10 / 252
    m: int = 1

    @property
    def dims(self) -> int:
        return self.m

    @property
    def times(self) -> np.ndarray:
        return uniform_times(self.T, self.m)

    def paths(self, Z: np.ndarray, construction: Construction = "standard") -> np.ndarray:
        return gbm_paths(self.S0, self.mu, self.sigma, Z, self.times, construction=construction)

    def payoff(self, S: np.ndarray) -> np.ndarray:
        return po.tail_indicator(S, self.level * self.S0)

    def value(self, Z: np.ndarray, construction: Construction = "standard") -> np.ndarray:
        return self.payoff(self.paths(Z, construction))

    @cached_property
    def exact(self) -> float:
        return an.gbm_tail_prob(self.S0, self.level * self.S0, self.T, self.mu, self.sigma)

    def controls(self, S: np.ndarray, Z: np.ndarray) -> dict[str, tuple[np.ndarray, float]]:
        return {"ST": (S[:, -1], self.S0 * np.exp(self.mu * self.T))}

    def score(self, S: np.ndarray) -> np.ndarray:
        """Larger is closer to the event (used by cross-entropy IS)."""
        return np.log(self.S0 / S[:, -1])

    @property
    def score_level(self) -> float:
        return float(np.log(1 / self.level))


@dataclass
class HestonProblem:
    """European call under Heston, simulated with QE on ``m`` steps (``dims = 2m``)."""

    name: str
    K: float = 100.0
    S0: float = 100.0
    r: float = 0.0
    T: float = 1.0
    m: int = 32
    p: HestonParams = field(default_factory=lambda: HestonParams(0.0175, 1.5768, 0.0398, 0.5751, -0.5711))

    @property
    def dims(self) -> int:
        return 2 * self.m

    @property
    def times(self) -> np.ndarray:
        return uniform_times(self.T, self.m)

    @property
    def disc(self) -> float:
        return float(np.exp(-self.r * self.T))

    def paths(self, Z: np.ndarray, construction: Construction = "standard") -> np.ndarray:
        return heston_paths(self.S0, self.r, self.p, Z, self.times)

    def payoff(self, S: np.ndarray) -> np.ndarray:
        return self.disc * po.call(S, self.K)

    def value(self, Z: np.ndarray, construction: Construction = "standard") -> np.ndarray:
        return self.payoff(self.paths(Z))

    @cached_property
    def exact(self) -> float:
        return an.heston_cos(self.S0, self.K, self.T, self.r, self.p)

    @property
    def bs_sigma(self) -> float:
        """Volatility of the Black-Scholes control: root of the expected average variance."""
        p, T = self.p, self.T
        avg_v = p.theta + (p.v0 - p.theta) * (1 - np.exp(-p.kappa * T)) / (p.kappa * T)
        return float(np.sqrt(avg_v))

    def controls(self, S: np.ndarray, Z: np.ndarray) -> dict[str, tuple[np.ndarray, float]]:
        """``S_T`` and a Black-Scholes call driven by the same price shocks (``rho Zv + sqrt(1-rho^2) Zs``)."""
        m, rho = self.m, self.p.rho
        w = rho * Z[:, :m] + np.sqrt(1 - rho**2) * Z[:, m:]
        G = gbm_paths(self.S0, self.r, self.bs_sigma, w, self.times)
        bs = an.bs_price(self.S0, self.K, self.T, self.r, self.bs_sigma)
        return {"ST": (self.disc * S[:, -1], self.S0), "bs_same_normals": (self.disc * po.call(G, self.K), bs)}


@dataclass
class AmericanPutProblem:
    """Put exercisable at ``m`` dates (Bermudan approximation of American); reference by binomial tree."""

    name: str
    K: float = 40.0
    S0: float = 36.0
    r: float = 0.06
    sigma: float = 0.2
    T: float = 1.0
    m: int = 50

    @property
    def dims(self) -> int:
        return self.m

    @property
    def times(self) -> np.ndarray:
        return uniform_times(self.T, self.m)

    def paths(self, Z: np.ndarray, construction: Construction = "standard") -> np.ndarray:
        return gbm_paths(self.S0, self.r, self.sigma, Z, self.times, construction=construction)

    @cached_property
    def exact(self) -> float:
        """American (continuous exercise) binomial price; the m-date Bermudan is slightly lower."""
        return an.american_put_binomial(self.S0, self.K, self.T, self.r, self.sigma)

    @cached_property
    def bermudan(self) -> float:
        """Binomial price with exercise only at the ``m`` simulation dates (what LSMC targets)."""
        return an.american_put_binomial(self.S0, self.K, self.T, self.r, self.sigma, exercise_dates=self.m)

    @cached_property
    def european(self) -> float:
        return an.bs_price(self.S0, self.K, self.T, self.r, self.sigma, kind="put")


def standard_problems() -> list:
    """The Phase 2 test estimators (PLAN.md): exact or cached-reference answers."""
    return [
        GBMProblem("call_atm", "call", 100.0),
        GBMProblem("call_otm20", "call", 120.0),
        GBMProblem("digital", "digital", 100.0),
        GBMProblem("asian_arith", "asian_arith", 100.0, m=12),
        GBMProblem("barrier_do", "barrier_do", 100.0, m=50, H=90.0),
        HestonProblem("heston_call"),
        TailProblem("tail_1d", T=1 / 252, sigma=0.6, level=0.9),
        TailProblem("tail_10d", T=10 / 252, sigma=0.6, level=0.7),
        TailProblem("tail_rare", T=10 / 252, sigma=0.6, level=0.5),
    ]
