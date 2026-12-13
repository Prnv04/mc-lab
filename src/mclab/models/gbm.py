"""GBM benchmark: normal returns with trailing historical volatility."""

from __future__ import annotations

import pandas as pd

from mclab.models.base import Innovation, oc_share


class GBMHistVol:
    """Variance = sample mean of squared close-to-close returns over the last ``window`` days."""

    def __init__(self, window: int = 63) -> None:
        self.name = "gbm_histvol"
        self.window = window
        self.share = 0.6

    def fit(self, train: pd.DataFrame) -> None:
        self.share = oc_share(train)

    def predict(self, hist: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
        v = (hist["r_cc"] ** 2).rolling(self.window).mean()
        var_cc = v.reindex(hist.index.union(days)).shift(1).reindex(days)
        return pd.DataFrame({"var_cc": var_cc.to_numpy(), "var_oc": self.share * var_cc.to_numpy()}, index=days)

    def innovation(self, day: pd.Timestamp | None = None) -> Innovation:
        return Innovation("normal")

