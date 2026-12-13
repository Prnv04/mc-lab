"""Phase 1 acceptance: plain MC matches every closed form within 3 standard errors.

Each case runs 200 independent replications (seeds 0..199). Two checks:
- the grand mean over all replications is within 3 standard errors of the exact value;
- at least 97% of the replications are individually within 3 standard errors
  (about 99.7% expected for an unbiased estimator).
Replications are small, so memory stays low; the module is marked slow.
"""

from collections.abc import Callable

import numpy as np
import pytest

from mclab.mc import analytic as an
from mclab.mc import paths, rng
from mclab.mc import payoffs as po

pytestmark = pytest.mark.slow
R = 200
S0, r, sig, T = 100.0, 0.05, 0.2, 1.0


def check(sample: Callable[[int], np.ndarray], exact: float, n_rep: int = R) -> None:
    means, ses = np.empty(n_rep), np.empty(n_rep)
    for s in range(n_rep):
        y = sample(s)
        means[s] = y.mean()
        ses[s] = y.std(ddof=1) / np.sqrt(len(y))
    grand_se = means.std(ddof=1) / np.sqrt(n_rep)
    z = (means.mean() - exact) / grand_se
    assert abs(z) < 3, f"grand mean {means.mean():.6f} vs exact {exact:.6f}, z = {z:.2f}"
    ok = np.abs(means - exact) <= 3 * np.where(ses > 0, ses, np.inf)
    assert ok.mean() >= 0.97, f"only {ok.mean():.1%} of replications within 3 SE"


def gbm_payoff(payoff: Callable[[np.ndarray], np.ndarray], n: int, steps: int = 1, mu: float = r,
               sigma: float = sig, horizon: float = T, disc: bool = True) -> Callable[[int], np.ndarray]:
    def sample(seed: int) -> np.ndarray:
        S = paths.gbm_paths(S0, mu, sigma, rng.pseudo_normals(n, steps, seed), horizon, steps)
        return (np.exp(-r * horizon) if disc else 1.0) * payoff(S)

    return sample


def test_european_call_atm() -> None:
    check(gbm_payoff(lambda S: po.call(S, 100.0), 4000), an.bs_price(S0, 100.0, T, r, sig))


def test_european_call_20pct_otm() -> None:
    check(gbm_payoff(lambda S: po.call(S, 120.0), 4000), an.bs_price(S0, 120.0, T, r, sig))


def test_european_put() -> None:
    check(gbm_payoff(lambda S: po.put(S, 95.0), 4000), an.bs_price(S0, 95.0, T, r, sig, kind="put"))


def test_digital_call() -> None:
    check(gbm_payoff(lambda S: po.digital_call(S, 105.0), 4000), an.bs_digital(S0, 105.0, T, r, sig))


def test_geometric_asian_discrete() -> None:
    t = paths.uniform_times(T, 12)
    check(gbm_payoff(lambda S: po.asian_geometric_call(S, 100.0), 4000, steps=12),
          an.geometric_asian_call(S0, 100.0, r, sig, t))


def test_down_and_out_continuous_via_bridge_survival() -> None:
    """Continuous monitoring: weight each path by the Brownian-bridge survival probability (exact for GBM)."""
    K, H, m = 100.0, 90.0, 25
    dt = T / m

    def sample(seed: int) -> np.ndarray:
        S = paths.gbm_paths(S0, r, sig, rng.pseudo_normals(4000, m, seed), T, m)
        x = np.log(S / H)
        surv = np.where((x[:, :-1] > 0) & (x[:, 1:] > 0),
                        1 - np.exp(-2 * x[:, :-1] * x[:, 1:] / (sig**2 * dt)), 0.0).prod(axis=1)
        return np.exp(-r * T) * surv * po.call(S, K)

    check(sample, an.down_and_out_call(S0, K, H, T, r, sig))


def test_down_and_out_discrete_vs_bgk() -> None:
    """BGK is an approximation (error O(1/m)), so the check allows 0.5% of the price on top of 3 SE."""
    K, H, m = 100.0, 90.0, 50
    exact = an.down_and_out_call_discrete(S0, K, H, T, r, sig, m)
    means = [np.exp(-r * T) * po.down_and_out_call(
        paths.gbm_paths(S0, r, sig, rng.pseudo_normals(4000, m, s), T, m), K, H).mean() for s in range(R)]
    se = np.std(means, ddof=1) / np.sqrt(R)
    assert abs(np.mean(means) - exact) < 3 * se + 0.005 * exact


def test_gbm_tail_probability() -> None:
    horizon, vol = 10 / 252, 0.6
    check(gbm_payoff(lambda S: po.tail_indicator(S, 0.7 * S0), 20000, mu=0.0, sigma=vol, horizon=horizon,
                     disc=False), an.gbm_tail_prob(S0, 0.7 * S0, horizon, 0.0, vol))


def test_merton_call() -> None:
    j = paths.JumpParams(lam=1.0, mu_j=-0.1, sigma_j=0.15)

    def sample(seed: int) -> np.ndarray:
        S = paths.merton_paths(S0, r, sig, j, rng.pseudo_normals(4000, 3, seed), T, 1)
        return np.exp(-r * T) * po.call(S, 100.0)

    check(sample, an.merton_call(S0, 100.0, T, r, sig, j.lam, j.mu_j, j.sigma_j))


def test_heston_qe_call_vs_cos() -> None:
    p = paths.HestonParams(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)

    def sample(seed: int) -> np.ndarray:
        S = paths.heston_paths(S0, 0.0, p, rng.pseudo_normals(4000, 2 * 50, seed), T, 50)
        return po.call(S, 100.0)

    check(sample, an.heston_cos(S0, 100.0, T, 0.0, p))
