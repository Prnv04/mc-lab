"""Phase 3: volatility forecasters, intraday scaling, ensemble, scoring and forecast objects."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mclab.eval import scoring
from mclab.mc import analytic as an
from mclab.mc.paths import GarchParams, HestonParams
from mclab.models import intraday
from mclab.models.base import Innovation, fit_std_t, rolling_forecasts
from mclab.models.ensemble import crps_weights, mixture_counts
from mclab.models.fhs import FHS
from mclab.models.forecast import build_forecast
from mclab.models.garch import Garch, garch_filter
from mclab.models.gbm import GBMHistVol
from mclab.models.har import HAR
from mclab.models.heston import HestonHist, calibrate_to_chain


def synthetic_panel(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """GJR-GARCH-t returns with RV = true variance x noise, overnight share 30%."""
    g = np.random.default_rng(seed)
    p = GarchParams(0.0, 2e-6, 0.05, 0.9, 0.08)
    h = np.empty(n)
    r = np.empty(n)
    h[0] = 1e-4
    nu = 6.0
    for t in range(n):
        e = g.standard_t(nu) * np.sqrt((nu - 2) / nu)
        r[t] = np.sqrt(h[t]) * e
        if t + 1 < n:
            h[t + 1] = p.omega + (p.alpha + p.gamma * (r[t] < 0)) * r[t] ** 2 + p.beta * h[t]
    idx = pd.bdate_range("2010-01-01", periods=n)
    oc = r * np.sqrt(0.7) + 0.0
    return pd.DataFrame({"r_cc": r, "r_oc": oc, "r_on": r - oc, "rv": 0.7 * h * g.lognormal(-0.02, 0.2, n),
                         "vix2": 1.2 * h}, index=idx)


PANEL = synthetic_panel()
DAYS = PANEL.index[1200:1263]


@pytest.mark.parametrize("model", [GBMHistVol(), Garch(), Garch(asym=True), FHS(), HAR(), HestonHist()],
                         ids=lambda m: m.name)
def test_no_look_ahead(model) -> None:
    """Changing returns on or after a forecast day must not change that day's forecast."""
    f1 = rolling_forecasts(model, PANEL, DAYS)
    shocked = PANEL.copy()
    cut = DAYS[30]
    shocked.loc[shocked.index >= cut, ["r_cc", "r_oc", "rv"]] *= 5.0
    f2 = rolling_forecasts(model, shocked, DAYS)
    before = DAYS < cut
    assert np.allclose(f1.loc[before, "var_cc"], f2.loc[before, "var_cc"])
    on_cut = DAYS == cut
    assert np.allclose(f1.loc[on_cut, "var_cc"], f2.loc[on_cut, "var_cc"])
    assert (f1["var_cc"] > 0).all() and (f1["var_oc"] <= f1["var_cc"] * 1.5).all()


def test_garch_filter_matches_arch() -> None:
    from arch import arch_model

    r = PANEL["r_cc"].to_numpy()[:1000]
    res = arch_model(100 * r, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False).fit(disp="off")
    pr = res.params
    p = GarchParams(0.0, pr["omega"] / 1e4, pr["alpha[1]"], pr["beta[1]"], pr["gamma[1]"])
    h = garch_filter(r, p, float(np.var(r)))[:-1]
    ours = np.sqrt(h[50:]) * 100
    theirs = np.asarray(res.conditional_volatility)[50:]
    assert np.allclose(ours, theirs, rtol=1e-3)


def test_garch_recovers_variance_level() -> None:
    m = Garch(asym=True)
    m.fit(PANEL.iloc[:1200])
    assert 0.85 < m.params.persistence() < 1.0
    assert 3.0 < m.params.nu < 15.0


def test_har_recovers_coefficients() -> None:
    g = np.random.default_rng(1)
    n = 3000
    rv = np.empty(n)
    rv[:22] = 1e-4
    for t in range(22, n):
        rv[t] = 1e-5 + 0.3 * rv[t - 1] + 0.3 * rv[t - 5: t].mean() + 0.3 * rv[t - 22: t].mean()
        rv[t] *= g.lognormal(-0.005, 0.1)
    idx = pd.bdate_range("2000-01-01", periods=n)
    r = np.sqrt(rv) * g.standard_normal(n)
    p = pd.DataFrame({"rv": rv, "r_cc": r, "r_oc": r, "vix2": rv}, index=idx)
    m = HAR(use_iv=False)
    m.fit(p)
    assert np.allclose(m.beta[1:], [0.3, 0.3, 0.3], atol=0.08)
    assert 0.8 < m.c_cc < 1.2 and m.nu > 10


def test_innovations_are_standardized() -> None:
    for inn in [Innovation("normal"), Innovation("t", nu=5.0),
                Innovation("empirical", resid=np.random.default_rng(0).standard_t(4, 5000))]:
        x = inn.sample(20000, 3)
        assert abs(x.mean()) < 0.02 and abs(x.var() - 1) < 0.06
    z = np.random.default_rng(0).standard_t(5, 20000) * np.sqrt(3 / 5)
    assert 4.0 < fit_std_t(z) < 6.5


def test_heston_shape_moments() -> None:
    m = HestonHist()
    m.fit(PANEL.iloc[:1200])
    m.predict(PANEL.iloc[:1200], PANEL.index[1200:1201])
    x = m.innovation(PANEL.index[1200]).sample(20000, 0)
    assert abs(x.mean()) < 0.03 and 0.8 < x.var() < 1.2


def test_chain_calibration_recovers_parameters() -> None:
    true = HestonParams(v0=0.04, kappa=1.5, theta=0.05, xi=0.5, rho=-0.7)
    S, r = 100.0, 0.03
    rows = []
    for T in (0.1, 0.25, 0.5, 1.0):
        for K in np.linspace(85, 115, 7):
            kind = "call" if K >= S else "put"
            price = float(np.atleast_1d(an.heston_cos(S, K, T, r, true, kind=kind, N=1024))[0])
            iv = an.implied_vol(price, S, K, T, r, kind=kind)
            rows.append({"T": T, "K": K, "kind": kind, "mid": price, "iv": iv})
    q = pd.DataFrame(rows)
    fit = calibrate_to_chain(q, S, r, N=512)
    p = fit.params
    assert fit.rmse_iv < 1e-3
    assert abs(p.v0 - true.v0) < 0.005 and abs(p.rho - true.rho) < 0.1 and abs(p.xi - true.xi) < 0.15


def test_intraday_weights_use_only_previous_sessions() -> None:
    g = np.random.default_rng(0)
    msq = pd.DataFrame(g.random((40, 390)), index=pd.bdate_range("2025-01-01", periods=40))
    w = intraday.prior_weights(msq, window=10, min_sessions=5)
    changed = msq.copy()
    changed.iloc[20] *= 100
    w2 = intraday.prior_weights(changed, window=10, min_sessions=5)
    assert np.allclose(w.iloc[:21], w2.iloc[:21], equal_nan=True)
    assert not np.allclose(w.iloc[21], w2.iloc[21])
    assert np.allclose(w.dropna().sum(axis=1), 1.0)


def test_rest_of_day_variance() -> None:
    w = np.full(390, 1 / 390)
    v = intraday.rest_of_day_variance(np.array([1e-4]), w, 195, np.array([0.5e-4]), np.array([1.0]), np.inf)
    assert np.isclose(v[0], 0.5e-4)
    # realized so far = 4x expected, kappa = 0: variance scales 4x
    v4 = intraday.rest_of_day_variance(np.array([1e-4]), w, 195, np.array([2e-4]), np.array([1.0]), 0.0)
    assert np.isclose(v4[0], 2e-4)
    vs = intraday.rest_of_day_variance(np.array([1e-4]), w, 195, np.array([2e-4]), np.array([1.0]), 0.5)
    assert 0.5e-4 < vs[0] < 2e-4


def test_scoring_matches_normal_closed_forms() -> None:
    x = np.random.default_rng(0).standard_normal((3, 40000))
    y = np.array([0.0, 1.0, -2.0])
    exact = y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / np.sqrt(np.pi)
    assert np.allclose(scoring.crps(x, y), exact, atol=0.01)
    assert np.allclose(scoring.pit(x, y), stats.norm.cdf(y), atol=0.01)
    assert np.allclose(scoring.log_score(x, y), -stats.norm.logpdf(y), atol=0.1)  # KDE smoothing bias in the tail


def test_dm_detects_better_forecast() -> None:
    g = np.random.default_rng(0)
    a = g.random(2000)
    assert scoring.diebold_mariano(a, a + 0.1)["stat"] < -10
    assert abs(scoring.diebold_mariano(a, g.permutation(a))["stat"]) < 3


def test_ensemble_weights_no_look_ahead_and_ordering() -> None:
    idx = pd.bdate_range("2025-01-01", periods=100)
    c = pd.DataFrame({"good": np.full(100, 1.0), "bad": np.full(100, 2.0)}, index=idx)
    w = crps_weights(c)
    assert np.allclose(w.iloc[0], 0.5) and np.isclose(w.iloc[50]["good"], 2 / 3)
    c2 = c.copy()
    c2.iloc[60:, 0] = 100.0
    assert np.allclose(crps_weights(c2).iloc[:61], w.iloc[:61])
    assert mixture_counts(np.array([0.333, 0.333, 0.334]), 100).sum() == 100


def test_forecast_object_errors_separated() -> None:
    members = {"a": (1e-4, Innovation("normal")), "b": (2e-4, Innovation("t", nu=5.0))}
    f_small = build_forecast("X", "2026-01-02", "1d", members, {"a": 0.5, "b": 0.5}, n=1024, n_rep=8)
    f_big = build_forecast("X", "2026-01-02", "1d", members, {"a": 0.5, "b": 0.5}, n=16384, n_rep=8)
    # numerical error shrinks with draws, model spread does not
    assert f_big.numerical_se["q0.05"] < f_small.numerical_se["q0.05"] / 2
    assert np.isclose(f_big.model_spread["sigma"], f_small.model_spread["sigma"], rtol=0.15)
    assert f_big.model_spread["sigma"] > 5 * f_big.numerical_se["sigma"]
    assert 0.4 < f_big.stats["p_up"] < 0.6 and f_big.stats["es95"] > f_big.stats["var95"] > 0
