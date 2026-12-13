"""HAR-RV-IV (Corsi 2009 with an implied-variance term).

``RV_{t+1} = b0 + b_d RV_d + b_w RV_w + b_m RV_m + b_iv VIX^2_t`` by OLS on
levels, with RV from 5-minute returns (open-to-close). Close-to-close and
open-to-close variances are ``c * RV_hat``, with the scale ``c`` estimated in the
training window (overnight returns and the 5-minute sampling make the raw RV a
biased proxy). The shape is a unit-variance Student-t fitted to the in-sample
standardized returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mclab.models.base import Innovation, fit_std_t


def har_features(p: pd.DataFrame) -> pd.DataFrame:
    """Regressors known at the close of each row's day."""
    rv = p["rv"]
    return pd.DataFrame({"const": 1.0, "rv_d": rv, "rv_w": rv.rolling(5).mean(),
                         "rv_m": rv.rolling(22).mean(), "vix2": p["vix2"]}, index=p.index)


class HAR:
    def __init__(self, use_iv: bool = True) -> None:
        self.use_iv = use_iv
        self.name = "har_rv_iv" if use_iv else "har_rv"
        self.cols = ["const", "rv_d", "rv_w", "rv_m"] + (["vix2"] if use_iv else [])

    def _rv_hat(self, p: pd.DataFrame) -> pd.Series:
        X = har_features(p)[self.cols]
        return pd.Series(np.maximum(X.to_numpy() @ self.beta, self.floor), index=p.index)

    def fit(self, train: pd.DataFrame) -> None:
        X = har_features(train)[self.cols]
        y = train["rv"].shift(-1)
        ok = X.notna().all(axis=1) & y.notna()
        self.beta = np.linalg.lstsq(X[ok].to_numpy(), y[ok].to_numpy(), rcond=None)[0]
        self.floor = float(train["rv"].quantile(0.01))
        rv_hat = self._rv_hat(train).shift(1)  # forecast for each day made the day before
        ok = rv_hat.notna()
        self.c_cc = float((train["r_cc"][ok] ** 2).mean() / rv_hat[ok].mean())
        self.c_oc = float((train["r_oc"][ok] ** 2).mean() / rv_hat[ok].mean())
        z = train["r_cc"][ok] / np.sqrt(self.c_cc * rv_hat[ok])
        self.nu = fit_std_t(z.to_numpy())

    def predict(self, hist: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
        rv_hat = self._rv_hat(hist.tail(60)).to_numpy()
        prev = hist.tail(60).index.searchsorted(days) - 1
        rv = rv_hat[prev]
        return pd.DataFrame({"var_cc": self.c_cc * rv, "var_oc": self.c_oc * rv}, index=days)

    def innovation(self, day: pd.Timestamp | None = None) -> Innovation:
        return Innovation("t", nu=self.nu)
