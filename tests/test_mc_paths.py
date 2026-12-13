"""Path generator properties: covariance, moments and the martingale property."""

import numpy as np
import pytest

from mclab.mc import paths, rng
from mclab.models.intraday_seasonality import flat_weights


@pytest.mark.parametrize("construction", ["standard", "brownian_bridge", "pca"])
def test_constructions_have_brownian_covariance(construction: str) -> None:
    t = np.array([0.1, 0.25, 0.3, 0.7, 1.0])  # uneven grid
    Z = rng.pseudo_normals(50_000, 5, seed=1)
    W = np.cumsum(paths.brownian_increments(Z, t, construction), axis=1)
    cov = np.cov(W, rowvar=False)
    assert np.allclose(cov, np.minimum.outer(t, t), atol=0.02)


def test_bridge_and_pca_are_exact_linear_maps() -> None:
    """For a single Z the constructions differ, but all are linear maps with the same covariance."""
    t = paths.uniform_times(1.0, 8)
    eye = np.eye(8)
    for c in ("brownian_bridge", "pca"):
        A = np.cumsum(paths.brownian_increments(eye, t, c), axis=1).T  # W = A @ z
        assert np.allclose(A @ A.T, np.minimum.outer(t, t))


def test_bridge_first_dimension_is_terminal_value() -> None:
    t = paths.uniform_times(2.0, 16)
    z = np.zeros((1, 16))
    z[0, 0] = 1.0
    W = np.cumsum(paths.brownian_increments(z, t, "brownian_bridge"), axis=1)
    assert np.isclose(W[0, -1], np.sqrt(2.0))


def test_gbm_mean_and_log_variance() -> None:
    S0, mu, sig, T = 100.0, 0.05, 0.2, 1.0
    S = paths.gbm_paths(S0, mu, sig, rng.pseudo_normals(100_000, 4, 2), T, n_steps=4)
    se = S[:, -1].std() / np.sqrt(len(S))
    assert abs(S[:, -1].mean() - S0 * np.exp(mu * T)) < 4 * se
    assert abs(np.log(S[:, -1]).var() - sig**2 * T) < 0.004


@pytest.mark.parametrize("scheme", ["qe", "euler"])
def test_heston_discounted_price_is_martingale(scheme: str) -> None:
    p = paths.HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=0.6, rho=-0.7)
    S = paths.heston_paths(100.0, 0.03, p, rng.pseudo_normals(50_000, 2 * 25, 3), 1.0, 25, scheme=scheme)
    disc = np.exp(-0.03) * S[:, -1]
    se = disc.std() / np.sqrt(len(disc))
    assert abs(disc.mean() - 100.0) < 4 * se
    assert np.all(S > 0)


def test_heston_variance_mean_reverts() -> None:
    p = paths.HestonParams(v0=0.09, kappa=2.0, theta=0.04, xi=0.5, rho=-0.5)
    _, V = paths.heston_paths(100.0, 0.0, p, rng.pseudo_normals(40_000, 40, 4), 1.0, 20, return_variance=True)
    expected = p.theta + (p.v0 - p.theta) * np.exp(-p.kappa * 1.0)
    assert abs(V[:, -1].mean() - expected) < 0.002
    assert np.all(V >= 0)


@pytest.mark.parametrize("dist", ["normal", "t", "fhs"])
def test_garch_stationary_variance(dist: str) -> None:
    resid = rng.pseudo_normals(5000, 1, 9)[:, 0] ** 3  # fat-tailed residuals for FHS
    p = paths.GarchParams(mu=0.0, omega=2e-6, alpha=0.08, beta=0.9, dist=dist, nu=6.0, residuals=resid)
    h_bar = p.unconditional_variance()
    S, h = paths.garch_paths(100.0, p, h_bar, rng.pseudo_normals(20_000, 60, 5), return_variance=True)
    r = np.diff(np.log(S), axis=1)
    assert abs(r.var() / h_bar - 1) < 0.1
    assert abs(h[:, -1].mean() / h_bar - 1) < 0.1


def test_gjr_leverage_raises_variance_after_down_moves() -> None:
    p = paths.GarchParams(mu=0.0, omega=1e-6, alpha=0.02, beta=0.9, gamma=0.12)
    z = np.array([[-2.0, 0.0], [2.0, 0.0]])
    _, h = paths.garch_paths(100.0, p, 1e-4, z, return_variance=True)
    assert h[0, 1] > h[1, 1]


def test_merton_mean_is_compensated() -> None:
    j = paths.JumpParams(lam=3.0, mu_j=-0.05, sigma_j=0.1)
    S = paths.merton_paths(100.0, 0.05, 0.2, j, rng.pseudo_normals(100_000, 3 * 10, 6), 1.0, 10)
    se = S[:, -1].std() / np.sqrt(len(S))
    assert abs(S[:, -1].mean() - 100 * np.exp(0.05)) < 4 * se


def test_bates_is_martingale() -> None:
    p = paths.HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=-0.6)
    j = paths.JumpParams(lam=1.0, mu_j=-0.1, sigma_j=0.1)
    S = paths.bates_paths(100.0, 0.02, p, j, rng.pseudo_normals(50_000, 4 * 20, 7), 1.0, 20)
    disc = np.exp(-0.02) * S[:, -1]
    assert abs(disc.mean() - 100) < 4 * disc.std() / np.sqrt(len(disc))


def test_intraday_session_variance_and_martingale() -> None:
    w = np.linspace(2, 1, 390) ** 2
    w /= w.sum()
    sig = 0.012
    steps = paths.step_variance_weights(w, 0, 5)
    assert np.isclose(steps.sum(), 1.0) and len(steps) == 78
    S = paths.intraday_paths(500.0, sig, w, rng.pseudo_normals(50_000, 78, 8), 0, 5)
    lr = np.log(S[:, -1] / 500.0)
    assert abs(lr.var() / sig**2 - 1) < 0.04
    assert abs(S[:, -1].mean() - 500.0) < 4 * S[:, -1].std() / np.sqrt(len(S))


def test_intraday_from_mid_session_uses_remaining_weights() -> None:
    w = flat_weights()
    steps = paths.step_variance_weights(w, 300, 5)
    assert len(steps) == 18 and np.isclose(steps.sum(), 90 / 390)


@pytest.mark.parametrize("nu", [4.0, 6.0, 12.0])
def test_t_innovations_match_exact_inverse_cdf(nu: float) -> None:
    from scipy import stats
    from scipy.special import ndtr

    z = rng.pseudo_normals(200, 50, seed=11) * 2.5  # includes values beyond the table range
    p = paths.GarchParams(mu=0.0, omega=1e-6, alpha=0.1, beta=0.8, dist="t", nu=nu)
    exact = -np.sign(z) * stats.t.ppf(ndtr(-np.abs(z)), nu) * np.sqrt((nu - 2) / nu)
    assert np.allclose(paths.garch_innovations(z, p), exact, rtol=1e-4, atol=1e-8)
