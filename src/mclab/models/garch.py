"""GARCH(1,1)-t, GJR-GARCH(1,1)-t and filtered historical simulation (FHS).

Parameters are estimated with ``arch`` on percent returns (zero mean, matching
the zero-drift convention). Between refits the conditional variance is
filtered forward with the fixed parameters in numpy, so each forecast for day
``t`` uses returns up to ``t-1`` only.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from mclab.mc.paths import GarchParams
from mclab.models.base import Innovation, oc_share


def garch_filter(r: np.ndarray, p: GarchParams, h0: float) -> np.ndarray:
    """``h[t]`` = conditional variance of ``r[t]`` given ``r[:t]``; returns ``len(r) + 1`` values."""
    h = np.empty(len(r) + 1)
    h[0] = h0
    for t, e in enumerate(r):
        h[t + 1] = p.omega + (p.alpha + p.gamma * (e < 0)) * e * e + p.beta * h[t]
    return h


class Garch:
    """``asym=False``: GARCH(1,1); ``asym=True``: GJR. ``dist`` "t" or "fhs" (normal QMLE + empirical shape)."""

    def __init__(self, asym: bool = False, dist: str = "t") -> None:
        self.asym, self.dist = asym, dist
        base = "gjr" if asym else "garch"
        self.name = "fhs" if dist == "fhs" else f"{base}_t"
        self.params: GarchParams | None = None
        self.param_cov: np.ndarray | None = None
        self.share = 0.6
        self.h0 = 1e-4

    def fit(self, train: pd.DataFrame) -> None:
        r = train["r_cc"].to_numpy()
        am = arch_model(100 * r, mean="Zero", vol="GARCH", p=1, o=int(self.asym), q=1,
                        dist="t" if self.dist == "t" else "normal", rescale=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = am.fit(disp="off", show_warning=False)
        pr = res.params
        self.param_cov = np.asarray(res.param_cov)
        self.params = GarchParams(
            mu=0.0, omega=pr["omega"] / 1e4, alpha=pr["alpha[1]"], beta=pr["beta[1]"],
            gamma=pr["gamma[1]"] if self.asym else 0.0,
            dist="t" if self.dist == "t" else "fhs", nu=float(pr.get("nu", np.inf)),
            residuals=np.asarray(res.std_resid) if self.dist == "fhs" else None)
        self.h0 = float(np.var(r))
        self.train_start = train.index[0]
        self.share = oc_share(train)

    def predict(self, hist: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
        h_hist = hist[hist.index >= self.train_start]
        h = garch_filter(h_hist["r_cc"].to_numpy(), self.params, self.h0)
        # h[k] is the variance of the k-th return of h_hist; h[-1] is for the day after its last row
        nxt = pd.Series(h[1:], index=h_hist.index)  # variance of the day after each row
        prev = h_hist.index.searchsorted(days) - 1
        var_cc = nxt.to_numpy()[prev]
        return pd.DataFrame({"var_cc": var_cc, "var_oc": self.share * var_cc}, index=days)

    def innovation(self, day: pd.Timestamp | None = None) -> Innovation:
        if self.dist == "fhs":
            return Innovation("empirical", resid=self.params.residuals)
        return Innovation("t", nu=self.params.nu)
