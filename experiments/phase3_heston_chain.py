"""Calibrate Heston to the stored option-chain snapshots (one per development ticker).

Spot is the last daily close before the snapshot, the rate is the latest 3-month
Treasury yield, and the dividend yield is implied from put-call parity on the
near-ATM quotes of each expiry (median across expiries). Writes
``results/phase3/heston_chain.json`` with the parameters, the implied-vol RMSE
of the fit and the historical-fallback parameters for comparison (annualized).

Usage: ``python experiments/phase3_heston_chain.py``
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from mclab.config import ROOT, universe
from mclab.mc import analytic as an
from mclab.models.heston import HestonHist, calibrate_to_chain, chain_quotes
from mclab.models.panel import daily_panel

OUT = ROOT / "results" / "phase3"


def implied_q(chain: pd.DataFrame, spot: float, r: float, asof: pd.Timestamp) -> float:
    """Dividend yield from put-call parity ``C - P = S e^{-qT} - K e^{-rT}`` on quotes within 5% of spot."""
    c = chain.copy()
    c["mid"] = 0.5 * (c["bid"] + c["ask"])
    c["T"] = (pd.to_datetime(c["expiry"]) - asof.tz_localize(None).normalize()).dt.days / 365.0
    c = c[(c["bid"] > 0) & c["T"].between(30 / 365, 1.0) & (c["strike"] / spot).between(0.95, 1.05)]
    piv = c.pivot_table(index=["T", "strike"], columns="type", values="mid").dropna()
    if piv.empty:
        return 0.0
    T = piv.index.get_level_values("T").to_numpy()
    K = piv.index.get_level_values("strike").to_numpy()
    fwd_disc = (piv["call"] - piv["put"]).to_numpy() + K * np.exp(-r * T)  # = S e^{-qT}
    q = -np.log(np.clip(fwd_disc / spot, 1e-6, None)) / T
    return float(np.clip(pd.Series(q).groupby(T).median().median(), 0.0, 0.08))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rates = pd.read_parquet(ROOT / "data" / "processed" / "rates.parquet").dropna()
    r = float(rates["DGS3MO"].iloc[-1]) / 100.0
    res = {}
    for tk in universe("dev"):
        files = sorted((ROOT / "data" / "raw" / "yfinance" / "options" / f"symbol={tk}").glob("snapshot=*.parquet"))
        if not files:
            continue
        chain = pd.read_parquet(files[-1])
        asof = pd.Timestamp(chain["snapshot_utc"].iloc[0])
        panel = daily_panel(tk)
        hist = panel[panel.index < asof.tz_localize(None).normalize()]
        spot = float(hist["close"].iloc[-1])
        q = implied_q(chain, spot, r, asof)
        quotes = chain_quotes(chain, spot, asof)
        fit = calibrate_to_chain(quotes, spot, r, q)
        p = fit.params
        # IV errors in vol points on the fitted surface (exact inversion)
        model = []
        for T, K, kind in zip(quotes["T"], quotes["K"], quotes["kind"], strict=True):
            price = float(np.atleast_1d(an.heston_cos(spot, K, T, r, p, q=q, kind=kind, N=1024))[0])
            model.append(an.implied_vol(price, spot, K, T, r, q, kind))
        iv_err = np.array(model) - quotes["iv"].to_numpy()
        hh = HestonHist()
        hh.fit(hist.tail(2500))
        ph = hh.p
        res[tk] = {
            "snapshot": str(asof), "spot": spot, "r": r, "q_implied": q, "n_quotes": fit.n_quotes,
            "chain": {"v0": p.v0, "kappa": p.kappa, "theta": p.theta, "xi": p.xi, "rho": p.rho,
                      "feller": bool(p.feller()), "atm_vol_now": float(np.sqrt(p.v0)),
                      "long_run_vol": float(np.sqrt(p.theta))},
            "iv_rmse_vol_points": float(np.sqrt(np.nanmean(iv_err**2))),
            "iv_mae_vol_points": float(np.nanmean(np.abs(iv_err))),
            "historical_fallback_annualized": {
                "v0": 252 * ph.v0, "kappa": 252 * ph.kappa, "theta": 252 * ph.theta, "xi": 252 * ph.xi,  # v_a = 252 v_d, dW_a = dW_d / sqrt(252)
                "rho": ph.rho, "vol_now": float(np.sqrt(252 * ph.v0)), "long_run_vol": float(np.sqrt(252 * ph.theta))},
        }
        print(f"{tk}: n={fit.n_quotes} q={q:.4f} v0={p.v0:.4f} kappa={p.kappa:.2f} theta={p.theta:.4f} "
              f"xi={p.xi:.2f} rho={p.rho:+.2f}  IV RMSE {100 * res[tk]['iv_rmse_vol_points']:.2f} vol pts", flush=True)
    (OUT / "heston_chain.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
