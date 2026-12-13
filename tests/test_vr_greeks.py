"""Monte Carlo Greeks: unbiasedness against exact Greeks and the CRN variance effect."""

from __future__ import annotations

import numpy as np
import pytest

from mclab.vr import greeks as g
from mclab.vr.core import run
from mclab.vr.problems import GBMProblem

CALL = GBMProblem("call", "call", 100.0, m=4)
GEO = GBMProblem("geo", "asian_geo", 100.0, m=12)
DIGITAL = GBMProblem("digital", "digital", 100.0)
N = 2**15


def _z(est, exact: float, bias_tol: float = 0.0) -> float:
    return (abs(est.value - exact) - bias_tol) / est.stderr


@pytest.mark.parametrize("greek", ["delta", "vega"])
@pytest.mark.parametrize("prob", [CALL, GEO, DIGITAL], ids=["call", "geo_asian", "digital"])
def test_likelihood_ratio_unbiased(prob: GBMProblem, greek: str) -> None:
    est = run(g.likelihood_ratio, prob, N, 1, greek=greek)
    assert _z(est, g.exact_greek(prob, greek)) < 4


@pytest.mark.parametrize("greek", ["delta", "vega"])
def test_pathwise_unbiased_for_call(greek: str) -> None:
    est = run(g.pathwise, CALL, N, 2, greek=greek)
    assert _z(est, g.exact_greek(CALL, greek)) < 4


def test_pathwise_rejects_discontinuous_payoff() -> None:
    with pytest.raises(ValueError):
        g.pathwise(DIGITAL, 100, 0)


@pytest.mark.parametrize("greek", ["delta", "vega"])
@pytest.mark.parametrize("prob", [CALL, GEO], ids=["call", "geo_asian"])
def test_finite_difference_crn_unbiased_up_to_h2(prob: GBMProblem, greek: str) -> None:
    est = run(g.finite_difference, prob, N, 3, greek=greek)
    exact = g.exact_greek(prob, greek)
    assert _z(est, exact, bias_tol=1e-3 * abs(exact)) < 4  # O(h^2) bias of the central difference


@pytest.mark.parametrize("greek", ["delta", "vega"])
def test_crn_cuts_finite_difference_variance(greek: str) -> None:
    crn = run(g.finite_difference, CALL, N, 4, greek=greek, crn=True)
    ind = run(g.finite_difference, CALL, N, 4, greek=greek, crn=False)
    assert crn.stderr < ind.stderr / 10


def test_pathwise_beats_likelihood_ratio_for_call_delta() -> None:
    pw = run(g.pathwise, CALL, N, 5)
    lr = run(g.likelihood_ratio, CALL, N, 5)
    assert pw.stderr < lr.stderr


@pytest.mark.parametrize("prob", [CALL, GEO], ids=["call", "geo_asian"])
def test_aad_matches_exact_greeks(prob: GBMProblem) -> None:
    pytest.importorskip("torch")
    from mclab.vr.greeks_aad import aad_greeks

    out = aad_greeks(prob, N, 6)
    for greek in ("delta", "vega"):
        v = out[greek]
        se = v.std(ddof=1) / np.sqrt(len(v))
        assert abs(v.mean() - g.exact_greek(prob, greek)) < 4 * se
    se_p = out["price"].std(ddof=1) / np.sqrt(len(out["price"]))
    assert abs(out["price"].mean() - prob.exact) < 4 * se_p


def test_aad_equals_pathwise_on_same_draws() -> None:
    """With identical normals, reverse-mode AD reproduces the hand-coded pathwise Greeks exactly."""
    pytest.importorskip("torch")
    from mclab.mc import rng
    from mclab.vr.greeks import _gbm_parts
    from mclab.vr.greeks_aad import aad_on_normals

    Z = rng.pseudo_normals(4096, CALL.dims, 7)
    price, delta, vega = aad_on_normals(CALL, Z)
    S, _, dS_dsig = _gbm_parts(CALL, Z)
    itm = S[:, -1] > CALL.K
    assert np.isclose(price, CALL.value(Z).mean(), rtol=1e-12)
    assert np.isclose(delta, (CALL.disc * itm * S[:, -1] / CALL.S0).mean(), rtol=1e-10)
    assert np.isclose(vega, (CALL.disc * itm * dS_dsig[:, -1]).mean(), rtol=1e-10)
