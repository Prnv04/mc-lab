"""Shared pieces of the volatility forecasters.

Every model forecasts, for each day ``t`` from information up to the close of
``t-1``:

* ``var_cc``: variance of the close-to-close log return of day ``t``;
* ``var_oc``: variance of the open-to-close (regular session) log return;
* an innovation shape: a standardized (mean 0, variance 1) distribution.

Forecast draws are ``sqrt(variance) * eps`` with zero drift (PLAN.md 3.4). The
draws are made by Monte Carlo from stratified uniforms (one stratum per draw,
randomly shifted), which is the 1-dimensional case of randomized QMC; Heston
shapes are simulated paths with antithetic normals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd
from scipy import optimize, stats

from mclab.mc import rng


def stratified_uniforms(n: int, seed: int) -> np.ndarray:
    """``(perm(i) + U_i) / n``: one uniform in each of ``n`` equal strata, in random order."""
    g = rng.generator(seed)
    return (g.permutation(n) + g.random(n)) / n


@dataclass
class Innovation:
    """Standardized innovation distribution (unit variance)."""

    kind: str = "normal"  # normal | t | empirical
    nu: float = np.inf
    resid: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.kind == "empirical":
            r = np.asarray(self.resid, dtype=float)
            r = r[np.isfinite(r)]
            self.resid = np.sort((r - r.mean()) / r.std())

    def ppf(self, u: np.ndarray) -> np.ndarray:
        if self.kind == "normal":
            return stats.norm.ppf(u)
        if self.kind == "t":
            return stats.t.ppf(u, self.nu) * np.sqrt((self.nu - 2.0) / self.nu)
        if self.kind == "empirical":
            n = len(self.resid)
            return np.interp(u, (np.arange(n) + 0.5) / n, self.resid)
        raise ValueError(self.kind)

    def sample(self, n: int, seed: int) -> np.ndarray:
        return self.ppf(stratified_uniforms(n, seed))


def fit_std_t(z: np.ndarray) -> float:
    """Degrees of freedom of a unit-variance Student-t fitted to ``z`` by maximum likelihood."""
    z = z[np.isfinite(z)]

    def nll(nu: float) -> float:
        s = np.sqrt((nu - 2.0) / nu)
        return -np.sum(stats.t.logpdf(z / s, nu) - np.log(s))

    return float(optimize.minimize_scalar(nll, bounds=(2.1, 100.0), method="bounded").x)


class VolModel(Protocol):
    """A daily volatility forecaster evaluated by rolling refits."""

    name: str

    def fit(self, train: pd.DataFrame) -> None:
        """Estimate parameters on ``train`` (daily panel rows strictly before the forecast days)."""

    def predict(self, hist: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
        """For each day in ``days``: ``var_cc``, ``var_oc`` from ``hist`` rows before that day."""

    def innovation(self, day: pd.Timestamp | None = None) -> Innovation:
        """Standardized shape of the forecast distribution."""


def oc_share(train: pd.DataFrame, window: int = 500) -> float:
    """Share of close-to-close variance that falls in the regular session."""
    t = train.tail(window)
    return float((t["r_oc"] ** 2).mean() / (t["r_cc"] ** 2).mean())


def rolling_forecasts(model: VolModel, panel: pd.DataFrame, days: pd.DatetimeIndex,
                      refit_every: int = 21, train_window: int = 2500) -> pd.DataFrame:
    """Out-of-sample forecasts for ``days``: refit every ``refit_every`` days on the previous
    ``train_window`` rows only, so no forecast uses information from its own day or later."""
    out = []
    for i in range(0, len(days), refit_every):
        block = days[i: i + refit_every]
        train = panel[panel.index < block[0]].tail(train_window)
        model.fit(train)
        f = model.predict(panel[panel.index < block[-1]], block)
        f["innovation"] = [model.innovation(d) for d in block]
        f["refit_date"] = block[0]
        out.append(f)
    return pd.concat(out)
