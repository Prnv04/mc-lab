"""Phase 2 acceptance: every VR estimator is unbiased (|z| < 4 over replications),
and its reported standard error is calibrated.

For each (method, problem) pair, ``R`` independent replications with ``N`` paths:
``z = (mean of estimates - exact) / sqrt(var(estimates)/R + se_ref^2)``.
Documented exceptions with small known biases (same-sample CV, moment matching,
LSMC, MLMC/MLQMC discretization) are tested with their own tolerances.
"""

from __future__ import annotations

import numpy as np
import pytest

from mclab.vr import (
    basic,
    conditional,
    control_variates,
    hermite_cv,
    importance,
    lsmc,
    moment_matching,
    qmc,
)
from mclab.vr import stratified as st
from mclab.vr.core import run
from mclab.vr.mlmc import HestonMLMC, mlmc, mlqmc
from mclab.vr.problems import AmericanPutProblem, GBMProblem, HestonProblem, standard_problems
from mclab.vr.reference import reference_stderr

pytestmark = pytest.mark.slow
R, N = 40, 2**12
PROBLEMS = {p.name: p for p in standard_problems()}
COMMON = [p for p in PROBLEMS if p != "tail_rare"]  # plain MC cannot see a 5e-9 event with 4096 paths

METHODS = {
    "plain": (basic.plain_mc, {}),
    "antithetic": (basic.antithetic, {}),
    "cv": (control_variates.control_variate, {}),
    "is_ce": (importance.importance, {"how": "ce"}),
    "strat_prop": (st.stratified, {}),
    "strat_neyman": (st.stratified, {"alloc": "neyman"}),
    "lhs": (st.latin_hypercube, {}),
    "qmc_bb": (qmc.qmc, {"construction": "brownian_bridge"}),
    "qmc_std": (qmc.qmc, {"construction": "standard"}),
    "hermite": (hermite_cv.hermite_cv, {}),
    "hermite_learned": (hermite_cv.hermite_cv, {"learned": True}),
}
CASES = [(m, p) for m in METHODS for p in COMMON]
CASES += [("is_ghs", p) for p in ("call_atm", "call_otm20", "asian_arith")]
CASES += [("is_ce", "tail_rare")]
METHODS["is_ghs"] = (importance.importance, {"how": "ghs"})


def replicate(fn, problem, n=N, r=R, **kw) -> tuple[np.ndarray, np.ndarray]:
    est = [run(fn, problem, n, 1000 + s, **kw) for s in range(r)]
    return np.array([e.value for e in est]), np.array([e.stderr for e in est])


def zscore(values: np.ndarray, exact: float, se_ref: float = 0.0) -> float:
    se = np.sqrt(values.var(ddof=1) / len(values) + se_ref**2)
    return float((values.mean() - exact) / se) if se > 0 else float(values.mean() != exact) * np.inf


@pytest.mark.parametrize(("method", "problem"), CASES)
def test_unbiased(method: str, problem: str) -> None:
    fn, kw = METHODS[method]
    p = PROBLEMS[problem]
    vals, ses = replicate(fn, p, **kw)
    z = zscore(vals, p.exact, reference_stderr(p))
    assert abs(z) < 4, f"{method} on {problem}: mean {vals.mean():.6g} vs {p.exact:.6g}, z = {z:.2f}"


@pytest.mark.parametrize("method", ["plain", "antithetic", "cv", "strat_prop", "strat_neyman", "qmc_bb", "hermite"])
@pytest.mark.parametrize("problem", ["call_atm", "asian_arith", "digital"])
def test_reported_stderr_is_calibrated(method: str, problem: str) -> None:
    fn, kw = METHODS[method]
    vals, ses = replicate(fn, PROBLEMS[problem], **kw)
    ratio = ses.mean() / vals.std(ddof=1)
    assert 0.6 < ratio < 1.6, f"reported SE / empirical SD = {ratio:.2f}"


def test_variance_reduction_actually_reduces_variance() -> None:
    p = PROBLEMS["asian_arith"]
    plain, _ = replicate(basic.plain_mc, p)
    # antithetic roughly halves the variance at best for an Asian call; CV and QMC do far better
    for fn, kw, limit in [(control_variates.control_variate, {}, 0.1), (qmc.qmc, {}, 0.2),
                          (basic.antithetic, {}, 0.8)]:
        v, _ = replicate(fn, p, **kw)
        assert v.var() < limit * plain.var()


def test_antithetic_fails_for_straddle_like_payoff() -> None:
    """Documented failure: for a symmetric payoff Y(Z) and Y(-Z) are positively correlated."""
    from mclab.mc import rng

    z = rng.pseudo_normals(200_000, 1, 0)[:, 0]
    y = np.abs(100 * np.exp(0.2 * z - 0.02) - 100)  # straddle at the money (one step)
    corr = np.corrcoef(y[: len(y) // 2], np.abs(100 * np.exp(-0.2 * z[: len(y) // 2] - 0.02) - 100))[0, 1]
    assert corr > 0  # pairs do not cancel: antithetic variance per unit cost > plain MC


def test_same_sample_cv_bias_is_small() -> None:
    p = PROBLEMS["asian_arith"]
    vals, _ = replicate(control_variates.control_variate, p, same_sample=True)
    assert abs(vals.mean() - p.exact) < 0.01


def test_moment_matching_bias_is_small() -> None:
    for name in ("call_atm", "asian_arith", "digital"):
        p = PROBLEMS[name]
        vals, _ = replicate(moment_matching.moment_matching, p)
        assert abs(vals.mean() - p.exact) < 4 * vals.std(ddof=1) / np.sqrt(R) + 0.002 * abs(p.exact)


def test_heston_conditional_mc() -> None:
    p = PROBLEMS["heston_call"]
    vals, _ = replicate(conditional.heston_conditional, p)
    assert abs(zscore(vals, p.exact)) < 4


def test_barrier_bridge_conditional_is_unbiased_for_continuous_monitoring() -> None:
    p = GBMProblem("b", "barrier_do", 100.0, m=25, H=90.0)
    vals, _ = replicate(conditional.barrier_continuous, p)
    assert abs(zscore(vals, conditional.barrier_continuous_exact(p))) < 4


def test_lsmc_documented_low_bias() -> None:
    """Out-of-sample LSMC on 50 dates is (weakly) below the American binomial price, and close to it."""
    p = AmericanPutProblem("am")
    for control in (False, True):
        vals, _ = replicate(lsmc.lsmc, p, n=2**14, r=20, control=control)
        assert vals.mean() < p.bermudan + 4 * vals.std(ddof=1) / np.sqrt(20)  # low-biased policy
        assert abs(vals.mean() - p.bermudan) < 0.03
        assert p.bermudan < p.exact  # 50 exercise dates are worth less than continuous exercise
        assert vals.mean() > p.european  # early exercise premium is captured


@pytest.mark.parametrize("fn", [mlmc, mlqmc])
def test_mlmc_reaches_target_accuracy(fn) -> None:
    prob = HestonMLMC()
    exact = HestonProblem("h").exact
    eps = 0.05
    errs = [fn(prob, eps, s).value - exact for s in range(5)]
    rmse = float(np.sqrt(np.mean(np.square(errs))))
    assert rmse < 2 * eps


def test_mlmc_variance_decays_across_levels() -> None:
    res = mlmc(HestonMLMC(), 0.02, 0)
    v = [lv["var"] for lv in res.levels[1:]]
    assert all(b < a for a, b in zip(v, v[1:], strict=False))


def test_combinations_unbiased():
    from mclab.vr import combos
    from mclab.vr.problems import standard_problems
    probs = {p.name: p for p in standard_problems()}
    cases = [(combos.rqmc_cv, probs["asian_arith"], {}), (combos.rqmc_cv, probs["call_atm"], {}),
             (combos.is_cv, probs["call_otm20"], {}), (combos.is_cv, probs["tail_10d"], {}),
             (combos.conditional_qmc, probs["heston_call"], {}),
             (combos.is_cv, probs["heston_call"], {"mask": combos.price_mask(probs["heston_call"])})]
    for fn, p, kw in cases:
        vals = np.array([np.mean(fn(p, 2**13, s, **kw)) for s in range(40)])
        z = (vals.mean() - p.exact) / (vals.std(ddof=1) / np.sqrt(len(vals)))
        assert abs(z) < 4, (fn.__name__, p.name, z)
