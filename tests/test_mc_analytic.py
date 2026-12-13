"""Closed-form references: published values, identities and cross-checks."""

import numpy as np
import pytest

from mclab.mc import analytic as an
from mclab.mc.paths import HestonParams

# Fang and Oosterlee (2008), Heston test case: S0 = K = 100, r = q = 0.
FO = HestonParams(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)


@pytest.mark.parametrize(("T", "ref"), [(1.0, 5.785155450), (10.0, 22.318945791474590)])
def test_heston_cos_matches_published_reference(T: float, ref: float) -> None:
    assert abs(an.heston_cos(100.0, 100.0, T, 0.0, FO) - ref) < 1e-4
    assert abs(an.heston_cos(100.0, 100.0, T, 0.0, FO) - ref) < 1e-6  # tighter than required


@pytest.mark.slow
@pytest.mark.parametrize("K", [70.0, 90.0, 110.0, 140.0])
def test_heston_cos_matches_quadrature_with_rates(K: float) -> None:
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.05, xi=0.4, rho=-0.7)
    cos = an.heston_cos(100.0, K, 0.5, 0.03, p, q=0.01)
    quad = an.heston_integral(100.0, K, 0.5, 0.03, p, q=0.01)
    assert abs(cos - quad) < 1e-6


def test_heston_put_call_parity_and_vectorized_strikes() -> None:
    K = np.array([80.0, 100.0, 120.0])
    c = an.heston_cos(100.0, K, 1.0, 0.02, FO, kind="call")
    pu = an.heston_cos(100.0, K, 1.0, 0.02, FO, kind="put")
    assert np.allclose(c - pu, 100.0 - K * np.exp(-0.02), atol=1e-10)


def test_heston_with_zero_vol_of_vol_limit_is_black_scholes() -> None:
    p = HestonParams(v0=0.04, kappa=1.0, theta=0.04, xi=1e-4, rho=0.0)
    assert abs(an.heston_cos(100.0, 105.0, 1.0, 0.03, p) - an.bs_price(100.0, 105.0, 1.0, 0.03, 0.2)) < 1e-4


def test_black_scholes_known_value_and_parity() -> None:
    assert abs(an.bs_price(100, 100, 1, 0.05, 0.2) - 10.450583572185565) < 1e-12
    c = an.bs_price(100, 95, 0.5, 0.03, 0.25, q=0.01)
    p = an.bs_price(100, 95, 0.5, 0.03, 0.25, q=0.01, kind="put")
    assert np.isclose(c - p, 100 * np.exp(-0.005) - 95 * np.exp(-0.015))


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind: str) -> None:
    S, K, T, r, s, q = 100.0, 110.0, 0.75, 0.03, 0.3, 0.01
    g = an.bs_greeks(S, K, T, r, s, q, kind)
    f = lambda **kw: an.bs_price(**{"S": S, "K": K, "T": T, "r": r, "sigma": s, "q": q, "kind": kind, **kw})  # noqa: E731
    h = 1e-4
    assert np.isclose(g.delta, (f(S=S + h) - f(S=S - h)) / (2 * h), atol=1e-6)
    assert np.isclose(g.gamma, (f(S=S + h) - 2 * f() + f(S=S - h)) / h**2, atol=1e-4)
    assert np.isclose(g.vega, (f(sigma=s + h) - f(sigma=s - h)) / (2 * h), atol=1e-5)
    assert np.isclose(g.rho, (f(r=r + h) - f(r=r - h)) / (2 * h), atol=1e-5)
    assert np.isclose(g.theta, -(f(T=T + h) - f(T=T - h)) / (2 * h), atol=1e-5)


def test_digital_is_minus_strike_derivative_of_call() -> None:
    h = 1e-4
    fd = -(an.bs_price(100, 100 + h, 1, 0.05, 0.2) - an.bs_price(100, 100 - h, 1, 0.05, 0.2)) / (2 * h)
    assert np.isclose(an.bs_digital(100, 100, 1, 0.05, 0.2), fd, atol=1e-7)


def test_geometric_asian_converges_to_kemna_vorst() -> None:
    t = np.linspace(1 / 20000, 1, 20000)
    assert abs(an.geometric_asian_call(100, 100, 0.05, 0.2, t) - an.kemna_vorst_call(100, 100, 1, 0.05, 0.2)) < 1e-3


def test_single_date_geometric_asian_is_black_scholes() -> None:
    assert np.isclose(an.geometric_asian_call(100, 95, 0.04, 0.3, np.array([0.5])), an.bs_price(100, 95, 0.5, 0.04, 0.3))


def test_barrier_limits() -> None:
    # far barrier -> vanilla; in + out parity holds by construction; S <= H -> 0
    assert np.isclose(an.down_and_out_call(100, 100, 1e-6, 1, 0.05, 0.2), an.bs_price(100, 100, 1, 0.05, 0.2))
    assert an.down_and_out_call(90, 100, 95, 1, 0.05, 0.2) == 0.0
    v_low = an.down_and_out_call(100, 100, 80, 1, 0.05, 0.2)
    v_high = an.down_and_out_call(100, 100, 95, 1, 0.05, 0.2)
    assert v_high < v_low < an.bs_price(100, 100, 1, 0.05, 0.2)
    # H > K branch is continuous with the H <= K branch at H = K
    assert np.isclose(an.down_and_out_call(100, 90 + 1e-9, 90, 1, 0.05, 0.2),
                      an.down_and_out_call(100, 90 - 1e-9, 90, 1, 0.05, 0.2), atol=1e-6)


def test_bgk_discrete_barrier_is_worth_more_than_continuous() -> None:
    cont = an.down_and_out_call(100, 100, 90, 1, 0.05, 0.2)
    disc = an.down_and_out_call_discrete(100, 100, 90, 1, 0.05, 0.2, n_monitor=12)
    assert disc > cont


def test_merton_reduces_to_black_scholes_without_jumps() -> None:
    assert np.isclose(an.merton_call(100, 100, 1, 0.05, 0.2, 0.0, 0.0, 0.1), an.bs_price(100, 100, 1, 0.05, 0.2))
    assert an.merton_call(100, 100, 1, 0.05, 0.2, 1.0, -0.1, 0.2) > an.bs_price(100, 100, 1, 0.05, 0.2)


def test_gbm_tail_prob() -> None:
    assert np.isclose(an.gbm_tail_prob(100, 100, 1, 0.5 * 0.04, 0.2), 0.5)
    assert an.gbm_tail_prob(100, 70, 1 / 252, 0.0, 0.2) < 1e-20


def test_bermudan_binomial_between_european_and_american() -> None:
    am = an.american_put_binomial(36, 40, 1, 0.06, 0.2, n_steps=2000)
    berm = an.american_put_binomial(36, 40, 1, 0.06, 0.2, n_steps=2000, exercise_dates=50)
    one = an.american_put_binomial(36, 40, 1, 0.06, 0.2, n_steps=2000, exercise_dates=1)
    assert one < berm < am
    assert abs(one - an.bs_price(36, 40, 1, 0.06, 0.2, kind="put")) < 2e-3  # single date = European


def test_implied_vol_inverts_black_scholes() -> None:
    for kind in ("call", "put"):
        p = an.bs_price(100, 90, 0.5, 0.03, 0.37, 0.01, kind)
        assert abs(an.implied_vol(p, 100, 90, 0.5, 0.03, 0.01, kind) - 0.37) < 1e-8
