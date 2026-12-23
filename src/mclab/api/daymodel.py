"""Per-ticker, per-session inputs for the forecast and the advisor, from data before the session only.

The same construction as the E7 backtest (``experiments/e7_backtest.py``): HAR-RV-IV
open-to-close variance, intraday variance seasonality from the previous 60 sessions,
volume profile from the previous 20 sessions, and an Abdi-Ranaldo half-spread from the
previous 20 sessions' 1-minute bars (clipped to 0.5-20 bp). GJR-GARCH-t and GBM with
63-day historical volatility are kept as further forecast members.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from mclab.api import nyse
from mclab.config import load_config, path
from mclab.models import intraday
from mclab.models.base import Innovation, rolling_forecasts
from mclab.models.garch import Garch
from mclab.models.gbm import GBMHistVol
from mclab.models.har import HAR
from mclab.models.panel import daily_panel

SESSION_MINUTES = 390
KAPPA = 0.2  # intraday shrinkage, chosen in E4 (results/E4/kappa_selection.csv)


def clear_caches() -> None:
    """Forget everything read from disk (after the nightly refresh or when a ticker is added)."""
    for f in (full_bars, panel, daily_panel, day_inputs):
        f.cache_clear()


def compress(x: np.ndarray, n: int) -> np.ndarray:
    """A 390-minute profile squeezed into ``n`` minutes, keeping its shape and total."""
    cum = np.concatenate([[0.0], np.cumsum(x)])
    return np.diff(np.interp(np.linspace(0, len(x), n + 1), np.arange(len(x) + 1), cum))


@lru_cache(maxsize=16)
def full_bars(symbol: str) -> pd.DataFrame:
    """1-minute bars of full regular sessions (390 minutes), sorted."""
    b = pd.read_parquet(path("data_processed") / "bars_1min" / f"symbol={symbol}.parquet",
                        columns=["session", "minute", "open", "high", "low", "close", "volume"])
    b["session"] = pd.to_datetime(b["session"]).astype("datetime64[ns]")
    full = b.groupby("session")["minute"].transform("size") == SESSION_MINUTES
    return b.loc[full].sort_values(["session", "minute"]).reset_index(drop=True)


@lru_cache(maxsize=16)
def panel(symbol: str) -> pd.DataFrame:
    return daily_panel(symbol)


def sessions(symbol: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(full_bars(symbol)["session"].unique()))


def abdi_ranaldo(b: pd.DataFrame) -> pd.Series:
    """Squared proportional spread per session from 1-minute close/high/low (Abdi and Ranaldo 2017)."""
    c = np.log(b["close"])
    eta = 0.5 * (np.log(b["high"]) + np.log(b["low"]))
    eta_next = eta.groupby(b["session"]).shift(-1)
    prod = (c - eta) * (c - eta_next)
    return (4.0 * prod.groupby(b["session"]).mean()).clip(lower=0.0)


@dataclass
class DayInputs:
    ticker: str
    session: pd.Timestamp
    minute_weights: np.ndarray  # 390 seasonality weights, sum 1
    minute_volume: np.ndarray  # 390 expected volumes
    half_spread: float
    members: dict[str, dict[str, float]]  # name -> {var_oc, var_cc}
    innovations: dict[str, Innovation]
    prev_close: float
    notes: list[str] = field(default_factory=list)
    normal: dict[str, dict[str, float]] = field(default_factory=dict)  # members before any half-day adjustment

    def next_days(self, days: list[pd.Timestamp]) -> dict[str, np.ndarray]:
        """Close-to-close variance per member for each of ``days`` (flat term structure; half days count less)."""
        share = float(load_config()["advisor"]["half_day_variance_share"])
        half = np.array([nyse.session_minutes(d) < SESSION_MINUTES for d in days])
        return {m: v["var_cc"] - half * (1.0 - share) * v["var_oc"] for m, v in self.normal.items()}


@lru_cache(maxsize=64)
def day_inputs(symbol: str, session: pd.Timestamp) -> DayInputs:
    """Inputs for ``session`` built from sessions strictly before it (works for a live day not in the data)."""
    session = pd.Timestamp(session).normalize()
    bars = full_bars(symbol)
    prior = bars[bars["session"] < session]
    sess = pd.DatetimeIndex(sorted(prior["session"].unique()))
    if len(sess) < 20:
        raise ValueError(f"{symbol}: fewer than 20 sessions before {session.date()}")
    notes = []
    msq = intraday.minute_sq_returns(prior.loc[prior["session"].isin(sess[-60:])]).mean()
    w = msq.to_numpy()
    w = pd.Series(w).rolling(5, center=True, min_periods=1).mean().to_numpy()
    w = w / w.sum()
    vol = prior[prior["session"].isin(sess[-20:])].groupby("minute")["volume"].mean().reindex(range(390))
    vol = np.maximum(vol.fillna(vol.mean()).to_numpy(), 1.0)
    recent = prior[prior["session"].isin(sess[-20:])]
    hs = float(np.clip(np.sqrt(abdi_ranaldo(recent).mean()) / 2, 0.5e-4, 20e-4))
    p = panel(symbol)
    days = pd.DatetimeIndex([session])
    members, innov = {}, {}
    for model in (HAR(), Garch(asym=True, dist="t"), GBMHistVol()):
        f = rolling_forecasts(model, p, days)
        members[model.name] = {"var_oc": float(f["var_oc"].iloc[0]), "var_cc": float(f["var_cc"].iloc[0])}
        innov[model.name] = f["innovation"].iloc[0]
    normal = {m: dict(v) for m, v in members.items()}
    n_min = nyse.session_minutes(session)
    if n_min < SESSION_MINUTES:
        cfg = load_config()["advisor"]
        share = float(cfg["half_day_variance_share"])
        w, vol = compress(w, n_min), compress(vol, n_min) * float(cfg["half_day_volume_share"])
        for m in members.values():
            m["var_cc"] -= (1.0 - share) * m["var_oc"]
            m["var_oc"] *= share
        notes.append(f"half day (closes at 13:00): variance set to {share:.0%} of a normal day, from only 4 past half days")
    hist = p[p.index < session]
    if hist.index[-1] < sess[-1]:
        notes.append("daily panel ends before the last intraday session")
    return DayInputs(symbol, session, w, vol, hs, members, innov, float(hist["close"].iloc[-1]), notes, normal)
