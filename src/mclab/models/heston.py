"""Heston: calibration to an option chain, and the historical fallback used for back-tests.

* ``calibrate_to_chain``: least squares on implied volatilities, approximated by
  vega-weighted price errors, with the COS pricer (``mc.analytic.heston_cos``).
  Only one chain snapshot is stored (no option history), so this is used for the
  live forecast, not for the rolling evaluation.
* ``HestonHist``: parameters from the daily variance proxy ``c * RV`` (weekly
  AR(1) for ``kappa`` and ``theta``, the CIR residual variance for ``xi``, the
  return/variance-change correlation for ``rho``), in daily units. Its 1-day
  shape is simulated with the QE scheme, so it carries the skew and kurtosis the
  parameters imply.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize

from mclab.mc import analytic as an
from mclab.mc import rng
from mclab.mc.paths import HestonParams, heston_paths
from mclab.models.base import Innovation

# ---------------------------------------------------------------- chain calibration

BOUNDS = {"v0": (1e-4, 1.5), "kappa": (0.05, 15.0), "theta": (1e-4, 1.5), "xi": (0.01, 3.0), "rho": (-0.99, 0.5)}


def chain_quotes(chain: pd.DataFrame, spot: float, asof: pd.Timestamp, min_days: int = 21, max_days: int = 400,
                 moneyness: tuple[float, float] = (0.8, 1.2)) -> pd.DataFrame:
    """Out-of-the-money options with two-sided quotes, as (T, K, kind, mid, iv) rows."""
    c = chain.copy()
    c["T"] = (pd.to_datetime(c["expiry"]) - pd.Timestamp(asof).tz_localize(None).normalize()).dt.days / 365.0
    c["mid"] = 0.5 * (c["bid"] + c["ask"])
    otm = ((c["type"] == "call") & (c["strike"] >= spot)) | ((c["type"] == "put") & (c["strike"] < spot))
    keep = (otm & (c["bid"] > 0) & (c["ask"] > c["bid"]) & c["T"].between(min_days / 365, max_days / 365)
            & (c["strike"] / spot).between(*moneyness) & c["impliedVolatility"].between(0.03, 3.0))
    q = c.loc[keep, ["T", "strike", "type", "mid", "impliedVolatility"]]
    return q.rename(columns={"strike": "K", "type": "kind", "impliedVolatility": "iv"}).reset_index(drop=True)


def _model_prices(x: np.ndarray, q: pd.DataFrame, spot: float, r: float, div: float, N: int) -> np.ndarray:
    p = HestonParams(*x)
    out = np.empty(len(q))
    for (T, kind), g in q.groupby(["T", "kind"]):
        out[g.index] = an.heston_cos(spot, g["K"].to_numpy(), T, r, p, q=div, kind=kind, N=N)
    return out


@dataclass
class ChainFit:
    params: HestonParams
    rmse_iv: float
    n_quotes: int


def calibrate_to_chain(q: pd.DataFrame, spot: float, r: float, div: float = 0.0, N: int = 512,
                       x0: HestonParams | None = None) -> ChainFit:
    """Fit (v0, kappa, theta, xi, rho) to the quotes; residuals are price errors divided by BS vega."""
    if len(q) < 10:
        raise ValueError(f"only {len(q)} usable quotes; need at least 10 to calibrate Heston")
    vega = np.array([an.bs_greeks(spot, K, T, r, iv, div, kind).vega
                     for T, K, kind, iv in zip(q["T"], q["K"], q["kind"], q["iv"], strict=True)])
    vega = np.maximum(vega, 1e-3 * spot * np.sqrt(q["T"].to_numpy()))
    mid = q["mid"].to_numpy()
    lo = [BOUNDS[k][0] for k in BOUNDS]
    hi = [BOUNDS[k][1] for k in BOUNDS]
    atm = float(np.median(q["iv"]) ** 2)
    start = [x0.v0, x0.kappa, x0.theta, x0.xi, x0.rho] if x0 else [atm, 2.0, atm, 0.6, -0.6]
    res = optimize.least_squares(lambda x: (_model_prices(x, q, spot, r, div, N) - mid) / vega,
                                 np.clip(start, lo, hi), bounds=(lo, hi), x_scale=[0.05, 1, 0.05, 0.3, 0.3],
                                 max_nfev=200)
    return ChainFit(HestonParams(*res.x), float(np.sqrt(np.mean(res.fun**2))), len(q))


# ---------------------------------------------------------------- historical fallback

class HestonShape(Innovation):
    """Standardized 1-day Heston log return simulated with QE (zero mean, unit variance by scaling)."""

    def __init__(self, p: HestonParams, n_steps: int = 4) -> None:
        super().__init__("heston")
        self.p, self.n_steps = p, n_steps
        k = p.kappa
        self.int_var = p.theta + (p.v0 - p.theta) * (1 - np.exp(-k)) / k  # E[int_0^1 v dt]

    def sample(self, n: int, seed: int) -> np.ndarray:
        Z = rng.antithetic_normals(n, 2 * self.n_steps, seed)
        S = heston_paths(1.0, 0.0, self.p, Z, 1.0, n_steps=self.n_steps)
        x = np.log(S[:, -1]) + 0.5 * self.int_var  # remove the -v/2 convexity term: zero-mean log return
        return x / np.sqrt(self.int_var)

    def ppf(self, u: np.ndarray) -> np.ndarray:  # pragma: no cover - simulation only
        raise NotImplementedError("Heston shapes are sampled, not inverted")


def heston_from_history(train: pd.DataFrame, c: float, step: int = 5) -> HestonParams:
    """Daily-unit Heston parameters from the variance proxy ``v_t = c * RV_t`` (non-overlapping weekly means)."""
    v = (c * train["rv"]).to_numpy()
    r = train["r_cc"].to_numpy()
    n = len(v) // step
    y = v[: n * step].reshape(n, step).mean(axis=1)
    rw = r[: n * step].reshape(n, step).sum(axis=1)
    b, a = np.polyfit(y[:-1], y[1:], 1)
    b = float(np.clip(b, 0.05, 0.995))
    kappa = -np.log(b) / step
    theta = float(np.clip(a / (1 - b), 0.2 * y.mean(), 5 * y.mean()))
    e = y[1:] - (a + b * y[:-1])
    xi2 = e.var() * 2 * kappa / (theta * (1 - b**2))
    xi = float(np.clip(np.sqrt(max(xi2, 1e-12)), 0.05 * np.sqrt(theta), 3.0 * np.sqrt(2 * kappa * theta) + 1e-6))
    rho = float(np.clip(np.corrcoef(rw[1:], np.diff(y))[0, 1], -0.95, 0.5))
    return HestonParams(v0=float(y[-1]), kappa=float(kappa), theta=theta, xi=xi, rho=rho)


class HestonHist:
    """Rolling-evaluation Heston with parameters from history and ``v0`` = mean proxy of the last 5 days."""

    def __init__(self) -> None:
        self.name = "heston_hist"
        self._v0: dict[pd.Timestamp, float] = {}

    def fit(self, train: pd.DataFrame) -> None:
        self.c_cc = float((train["r_cc"] ** 2).mean() / train["rv"].mean())
        self.c_oc = float((train["r_oc"] ** 2).mean() / train["rv"].mean())
        self.p = heston_from_history(train, self.c_cc)

    def predict(self, hist: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
        v5 = (self.c_cc * hist["rv"]).rolling(5).mean()
        prev = hist.index.searchsorted(days) - 1
        v0 = v5.to_numpy()[prev]
        k, th = self.p.kappa, self.p.theta
        int_var = th + (v0 - th) * (1 - np.exp(-k)) / k
        self._v0 = dict(zip(days, v0, strict=True))
        return pd.DataFrame({"var_cc": int_var, "var_oc": int_var * self.c_oc / self.c_cc}, index=days)

    def innovation(self, day: pd.Timestamp | None = None) -> Innovation:
        p = self.p
        return HestonShape(HestonParams(self._v0.get(day, p.v0), p.kappa, p.theta, p.xi, p.rho))
