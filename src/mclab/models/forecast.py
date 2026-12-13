"""Forecast objects with the error decomposition of PLAN.md Phase 3, step 6.

* ``numerical_se``: Monte Carlo standard error of each reported statistic, from
  ``n_rep`` independent replications (each with stratified draws, i.e. after
  variance reduction). It shrinks as the number of draws grows.
* ``model_spread``: the dispersion of each statistic across the ensemble members
  (weighted standard deviation), plus parameter uncertainty where a model has a
  parameter covariance (GARCH family: the next-day volatility spread over draws
  from the estimates' asymptotic normal distribution). It does not shrink with
  more draws: it is model error, reported separately.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mclab.mc import rng
from mclab.mc.paths import GarchParams
from mclab.models.base import Innovation
from mclab.models.ensemble import mixture_samples
from mclab.models.garch import Garch, garch_filter
from mclab.vr.core import split_seeds

LEVELS = (0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975)


def stats_of(x: np.ndarray) -> dict[str, float]:
    """Statistics of a sample of log returns: quantiles, P(up), 95% VaR and ES (as losses), sigma."""
    q = np.quantile(x, LEVELS)
    var95 = -np.quantile(x, 0.05)
    tail = x[x <= -var95]
    out = {f"q{lv:g}": float(v) for lv, v in zip(LEVELS, q, strict=True)}
    out.update(p_up=float((x > 0).mean()), var95=float(var95), es95=float(-tail.mean()), sigma=float(x.std()))
    return out


@dataclass
class Forecast:
    ticker: str
    asof: str
    horizon: str
    stats: dict[str, float]
    numerical_se: dict[str, float]
    model_spread: dict[str, float]
    weights: dict[str, float]
    n_draws: int
    drift: str = "zero"
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def member_draws(var: float, innov: Innovation, n: int, seed: int) -> np.ndarray:
    return np.sqrt(var) * innov.sample(n, seed)


def build_forecast(ticker: str, asof: str, horizon: str, members: dict[str, tuple[float, Innovation]],
                   weights: dict[str, float], n: int = 8192, n_rep: int = 8, seed: int = 0,
                   param_spread: dict[str, float] | None = None) -> Forecast:
    """Ensemble forecast of the log return over ``horizon`` from member (variance, shape) pairs."""
    names = list(members)
    w = np.array([weights[k] for k in names], dtype=float)
    w = w / w.sum()
    per_rep = []
    member_stats: dict[str, dict[str, float]] = {}
    for r, s in enumerate(split_seeds(seed, n_rep)):
        draws = [member_draws(members[k][0], members[k][1], n, int(s) + 17 * j)[None, :] for j, k in enumerate(names)]
        mix = mixture_samples(draws, w[None, :])[0]
        per_rep.append(stats_of(mix))
        if r == 0:
            member_stats = {k: stats_of(d[0]) for k, d in zip(names, draws, strict=True)}
    df = pd.DataFrame(per_rep)
    est = df.mean().to_dict()
    se = (df.std(ddof=1) / np.sqrt(n_rep)).to_dict()
    ms = pd.DataFrame(member_stats).T  # members x stats
    mean = (ms.mul(w, axis=0)).sum()
    spread = np.sqrt((ms.sub(mean, axis=1) ** 2).mul(w, axis=0).sum()).to_dict()
    if param_spread:
        spread.update({f"param_sigma_{k}": v for k, v in param_spread.items()})
    return Forecast(ticker, asof, horizon, est, se, spread, dict(zip(names, w.tolist(), strict=True)), n * n_rep)


def garch_param_spread(model: Garch, hist: pd.DataFrame, n_draws: int = 50, seed: int = 0, window: int = 500) -> float:
    """Std of the next-day volatility over parameter draws from the fitted asymptotic normal."""
    if model.param_cov is None:
        return float("nan")
    p = model.params
    keys = ["omega", "alpha", "gamma", "beta"] if model.asym else ["omega", "alpha", "beta"]
    centre = np.array([p.omega * 1e4, p.alpha] + ([p.gamma] if model.asym else []) + [p.beta])
    cov = model.param_cov[: len(centre), : len(centre)]
    g = rng.generator(seed)
    r = hist["r_cc"].to_numpy()[-window:]
    sig = []
    for th in g.multivariate_normal(centre, cov, size=n_draws):
        d = dict(zip(keys, th, strict=True))
        if d["omega"] <= 0 or d["alpha"] < 0 or d["beta"] < 0 or d["alpha"] + d["beta"] + 0.5 * d.get("gamma", 0) >= 1:
            continue
        q = GarchParams(0.0, d["omega"] / 1e4, d["alpha"], d["beta"], d.get("gamma", 0.0))
        sig.append(np.sqrt(garch_filter(r, q, float(np.var(r)))[-1]))
    return float(np.std(sig)) if len(sig) > 1 else float("nan")
