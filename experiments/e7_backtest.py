"""E7: advisor backtest on held-out real trading days.

For each of the last ``N_DAYS`` full sessions of each ticker, a position of about
50,000 USD (``q0 = round(50,000 / open)`` shares) and a 25,000 USD buy budget are
managed from the open to the close at 5-minute decisions, on the real 1-minute
prices (the price at decision ``t`` is the close of the minute before it).

Each morning the advisor builds its day model from data before that session
only: the HAR-RV-IV open-to-close variance forecast of Phase 3, the intraday
variance seasonality of the previous 60 sessions, the volume profile of the
previous 20 sessions, and a half-spread from the Abdi-Ranaldo (2017) estimator on
the previous 20 sessions' 1-minute high/low/close bars (no quote data was
downloaded; clipped to 0.5-20 bp). Its policy is the exact DP policy for that
model (Medium risk aversion, zero drift: no signal passed the gate, so the
advice is risk management only). ``advisor_live`` applies the live app's rule
(``rollout_advisor.choose`` with the configured 1 USD minimum on the gain of the
plan over holding to the close) to the exact DP values; ``advisor_step_rule`` is
the app's earlier rule, which asked every single trade to gain 1 USD. The live app
estimates the same values by rollout: ``live_check`` replays the full rollout
advisor, with the app's settings, on the last ``CHECK_DAYS`` sessions per ticker.

Compared on the same real paths and the same cost model: DP under a GBM model
with 63-day historical volatility and flat seasonality (model-error ablation),
hold, TWAP and Almgren-Chriss (both to flat by the close), and myopic one-step
MC (5 seeds). Reported: mean P&L, std, Sharpe of daily P&L, CVaR95, mean max
intraday drawdown, and paired bootstrap 95% CIs of the differences to HOLD.
Writes ``results/E7/``. Usage: python experiments/e7_backtest.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from mclab.config import load_config, path, universe  # noqa: E402
from mclab.models import intraday  # noqa: E402
from mclab.models.base import rolling_forecasts  # noqa: E402
from mclab.models.gbm import GBMHistVol  # noqa: E402
from mclab.models.har import HAR  # noqa: E402
from mclab.models.panel import daily_panel  # noqa: E402
from mclab.rl import baselines, dp_solver  # noqa: E402
from mclab.rl.costs import CostModel  # noqa: E402
from mclab.rl.env import Spec, State, default_cap, lam_from_gamma, simulate  # noqa: E402
from mclab.rl.market import Day, interval_weights  # noqa: E402
from mclab.rl.rollout_advisor import advise, choose  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
N_DAYS = 60
CHECK_DAYS = 2
POSITION_USD = 50_000.0
B_MAX = 25_000.0
DT = 5
ETA = 0.1
GAMMA = json.loads((path("results") / "phase4" / "acceptance.json").read_text())["gamma"]["medium"]
OUT = path("results") / "E7"
ADV = load_config()["advisor"]
MIN_GAIN = float(ADV["min_gain_usd"])


def load_full_bars(symbol: str) -> pd.DataFrame:
    b = pd.read_parquet(path("data_processed") / "bars_1min" / f"symbol={symbol}.parquet",
                        columns=["session", "minute", "open", "high", "low", "close", "volume"])
    b["session"] = pd.to_datetime(b["session"]).astype("datetime64[ns]")
    full = b.groupby("session")["minute"].transform("size") == 390
    return b.loc[full].sort_values(["session", "minute"]).reset_index(drop=True)


def abdi_ranaldo(b: pd.DataFrame) -> pd.Series:
    """Squared proportional spread per session from 1-minute close/high/low (Abdi and Ranaldo 2017)."""
    c = np.log(b["close"])
    eta = 0.5 * (np.log(b["high"]) + np.log(b["low"]))
    eta_next = eta.groupby(b["session"]).shift(-1)
    prod = (c - eta) * (c - eta_next)
    return (4.0 * prod.groupby(b["session"]).mean()).clip(lower=0.0)


def prepare(ticker: str, n_days: int) -> list[dict]:
    """Per held-out day: real decision prices and the two day models (HAR and GBM)."""
    panel = daily_panel(ticker)
    bars = load_full_bars(ticker)
    sessions = pd.DatetimeIndex(sorted(bars["session"].unique()))
    sessions = sessions[sessions.isin(panel.index)]
    w = intraday.prior_weights(intraday.minute_sq_returns(bars)).reindex(sessions)
    days = sessions[w.notna().all(axis=1).to_numpy()][-n_days:]
    fc_har = rolling_forecasts(HAR(), panel, days)
    fc_gbm = rolling_forecasts(GBMHistVol(), panel, days)
    vol = bars.pivot_table(index="session", columns="minute", values="volume").reindex(sessions)
    vol5 = vol.T.groupby(np.arange(390) // DT).sum().T
    vol_prof = vol5.rolling(20, min_periods=10).mean().shift(1)
    s2 = abdi_ranaldo(bars).reindex(sessions)
    hs = (np.sqrt(s2.rolling(20, min_periods=10).mean().shift(1)) / 2).clip(0.5e-4, 20e-4)
    close = bars.pivot_table(index="session", columns="minute", values="close")
    first_open = bars[bars["minute"] == 0].set_index("session")["open"]
    out = []
    for d in days:
        S = np.concatenate([[first_open[d]], close.loc[d].to_numpy()[DT - 1::DT]])  # 79 decision prices
        wi = interval_weights(w.loc[d].to_numpy(), DT)
        V = np.maximum(vol_prof.loc[d].to_numpy(), 1.0)
        out.append({"ticker": ticker, "date": d, "S": S, "half_spread": float(hs.loc[d]),
                    "var_har": float(fc_har.loc[d, "var_oc"]), "var_gbm": float(fc_gbm.loc[d, "var_oc"]),
                    "w": wi, "volume": V})
    return out


def day_model(rec: dict, model: str) -> Day:
    n = 390 // DT
    if model == "har":
        var = rec["var_har"] * rec["w"]
    else:
        var = np.full(n, rec["var_gbm"] / n)
    return Day(S0=float(rec["S"][0]), var=var, volume=rec["volume"], mu=np.zeros(n))


def real_shocks(rec: dict, day: Day) -> np.ndarray:
    """The innovations that make the model's step reproduce the real prices exactly."""
    S = rec["S"]
    return ((S[1:] / S[:-1] - 1.0 - day.mu) / np.sqrt(day.var))[None, :]


def max_drawdown(cum: np.ndarray) -> float:
    return float((np.maximum.accumulate(np.concatenate([[0.0], cum])) - np.concatenate([[0.0], cum])).max())


def hold_value(spec: Spec, day: Day, st: State) -> float:
    """Exact objective of never trading again (hold mode, zero drift): minus the expected risk charge."""
    if spec.mode != "hold" or np.any(day.mu):
        raise ValueError("closed form for hold mode with zero drift only")
    v = day.var[st.t:]
    growth = np.cumprod(np.concatenate([[1.0], 1.0 + v[:-1]]))  # E[S_k^2] / S_t^2
    return float(-spec.lam * (float(st.q[0]) * float(st.S[0])) ** 2 * (v * growth).sum())


def gated(dp: dp_solver.DPSolution, gate: str):
    """The app's decision rule on the exact DP values (one real path at a time)."""
    def pol(st: State, spec: Spec, day: Day) -> np.ndarray:
        Q = dp.q_values(st.t, st.S, st.q, st.b)[0]
        gain, dgain = Q - Q[0], Q - hold_value(spec, day, st)
        return np.array([dp.actions[choose(gain, gain, dgain, dgain, MIN_GAIN, gate)]])
    return pol


def rollout_live(dp: dp_solver.DPSolution):
    """The live advisor itself, with the app's simulation settings."""
    def pol(st: State, spec: Spec, day: Day) -> np.ndarray:
        return np.array([advise(spec, day, st, dp.policy, level=float(ADV["ci_level"]), min_gain=MIN_GAIN,
                                seed=st.t).u])
    return pol


def check_ticker(ticker: str) -> list[dict]:
    """Full rollout advisor against the same rule on the DP values, on the same real days."""
    rows = []
    for rec in prepare(ticker, CHECK_DAYS):
        S0 = float(rec["S"][0])
        q0 = int(round(POSITION_USD / S0))
        spec = Spec(q0=q0, B_max=B_MAX, cap=default_cap(q0, B_MAX, S0), lam=lam_from_gamma(GAMMA, q0, B_MAX, S0),
                    costs=CostModel(rec["half_spread"], ETA, 0.0))
        day = day_model(rec, "har")
        dp = dp_solver.solve(spec, day, nb=3)
        z = real_shocks(rec, day)
        a = simulate(spec, day, gated(dp, "day"), z, keep_paths=True)
        b = simulate(spec, day, rollout_live(dp), z, keep_paths=True)
        ua, ub = a["u"][0], b["u"][0]
        rows.append({"ticker": ticker, "date": rec["date"], "pnl_rule_on_dp": float(a["pnl"][0]),
                     "pnl_rollout": float(b["pnl"][0]), "cost_rule_on_dp": float(a["cost"][0]),
                     "cost_rollout": float(b["cost"][0]), "q0": q0, "q_final_rule_on_dp": int(a["q_final"][0]),
                     "q_final_rollout": int(b["q_final"][0]), "trades_rule_on_dp": int((ua != 0).sum()),
                     "trades_rollout": int((ub != 0).sum()), "spent_rollout": float(b["spent"][0]),
                     "max_abs_position_gap": int(np.abs(np.cumsum(ua) - np.cumsum(ub)).max())})
    return rows


def run_day(rec: dict) -> list[dict]:
    S0 = float(rec["S"][0])
    q0 = int(round(POSITION_USD / S0))
    spec = Spec(q0=q0, B_max=B_MAX, cap=default_cap(q0, B_MAX, S0), lam=lam_from_gamma(GAMMA, q0, B_MAX, S0),
                costs=CostModel(rec["half_spread"], ETA, 0.0))
    d_har, d_gbm = day_model(rec, "har"), day_model(rec, "gbm")
    dp_har = dp_solver.solve(spec, d_har, nb=3)
    pols = {"advisor_dp_har": (dp_har.policy, d_har),
            "advisor_live": (gated(dp_har, "day"), d_har), "advisor_step_rule": (gated(dp_har, "step"), d_har),
            "dp_gbm_histvol": (dp_solver.solve(spec, d_gbm, nb=3).policy, d_gbm),
            "hold": (baselines.hold, d_har), "twap": (baselines.twap, d_har),
            "almgren_chriss": (baselines.almgren_chriss(spec, d_har), d_har)}
    for s in SEEDS:
        pols[f"myopic_mc_s{s}"] = (baselines.myopic_mc(256, seed=s), d_har)
    rows = []
    for name, (pol, day) in pols.items():
        z = real_shocks(rec, day)
        out = simulate(spec, day, pol, z, keep_paths=True)
        # per-interval P&L along the real path, for the drawdown
        u = out["u"][0]
        q = spec.q0 + np.concatenate([[0], np.cumsum(u)])
        S = rec["S"]
        cost = np.array([spec.costs.cost(np.array([u[t]]), np.array([S[t]]), day.volume[t])[0] for t in range(len(u))])
        step_pnl = q[1:] * np.diff(S) - cost
        rows.append({"ticker": rec["ticker"], "date": rec["date"], "policy": name, "pnl": float(out["pnl"][0]),
                     "pnl_check": float(step_pnl.sum()), "cost": float(out["cost"][0]),
                     "shares_traded": int(np.abs(u).sum()), "n_trades": int((u != 0).sum()), "q_final": int(out["q_final"][0]),
                     "spent": float(out["spent"][0]), "max_dd": max_drawdown(np.cumsum(step_pnl)),
                     "position_usd": q0 * S0, "half_spread_bp": rec["half_spread"] * 1e4,
                     "sigma_har": np.sqrt(rec["var_har"]), "sigma_gbm": np.sqrt(rec["var_gbm"]),
                     "realized_oc": float(np.log(S[-1] / S[0]))})
    return rows


def run_ticker(job: tuple) -> list[dict]:
    ticker, n_days = job
    rows = []
    for rec in prepare(ticker, n_days):
        rows += run_day(rec)
    return rows


def bootstrap_ci(x: np.ndarray, stat, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    vals = np.array([stat(x[i]) for i in idx])
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summary-only", action="store_true", help="rewrite the summary from daily_results.csv")
    ap.add_argument("--live-check", action="store_true", help="only replay the full rollout advisor (slow)")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    tickers = universe()[:2] if args.quick else universe()
    n_days = 10 if args.quick else N_DAYS
    OUT.mkdir(parents=True, exist_ok=True)
    if args.live_check:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tickers))) as pool:
            chk = pd.DataFrame([r for rs in pool.map(check_ticker, tickers) for r in rs])
        assert (chk["spent_rollout"] <= B_MAX + 1e-9).all(), "budget cap violated"
        chk.to_csv(OUT / "live_check.csv", index=False)
        args.summary_only = True
    if args.summary_only:
        df = pd.read_csv(OUT / "daily_results.csv", parse_dates=["date"])
        summarize(df, args.quick, tickers, n_days)
        return
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tickers))) as pool:
        rows = [r for rs in pool.map(run_ticker, [(t, n_days) for t in tickers]) for r in rs]
    df = pd.DataFrame(rows)
    assert np.allclose(df["pnl"], df["pnl_check"], atol=1e-6), "P&L bookkeeping mismatch"
    assert (df["spent"] <= B_MAX + 1e-9).all(), "budget cap violated"
    df.to_csv(OUT / "daily_results.csv", index=False)
    summarize(df, args.quick, tickers, n_days)


def summarize(df: pd.DataFrame, quick: bool, tickers: list[str], n_days: int) -> None:
    my = df["policy"].str.startswith("myopic_mc")
    seeds_tab = df[my].groupby("policy")["pnl"].agg(["mean", "std"])
    df = df.assign(policy=np.where(my, "myopic_mc", df["policy"]))
    df = df.groupby(["ticker", "date", "policy"], as_index=False).mean(numeric_only=True)
    piv = df.pivot_table(index=["ticker", "date"], columns="policy", values="pnl")
    spent_max = df.groupby("policy")["spent"].max()
    rows = []
    for p in piv.columns:
        x = piv[p].to_numpy()
        d = x - piv["hold"].to_numpy()
        tail = np.sort(x)[: max(1, len(x) // 20)].mean()
        sub = df[df["policy"] == p]
        lo, hi = bootstrap_ci(d, np.mean)
        slo, shi = bootstrap_ci(np.stack([x, piv["hold"].to_numpy()], 1),
                                lambda a: a[:, 0].std(ddof=1) / a[:, 1].std(ddof=1), n=5000)
        rows.append({"policy": p, "mean_pnl": x.mean(), "std_pnl": x.std(ddof=1),
                     "sharpe_daily": x.mean() / x.std(ddof=1), "cvar95": tail,
                     "mean_max_drawdown": sub["max_dd"].mean(), "mean_cost": sub["cost"].mean(),
                     "mean_shares_traded": sub["shares_traded"].mean(), "mean_trades": sub["n_trades"].mean(),
                     "days_with_a_trade": (sub["n_trades"] > 0).mean(),
                     "diff_vs_hold": d.mean(), "diff_ci_lo": lo, "diff_ci_hi": hi,
                     "std_ratio_vs_hold": x.std(ddof=1) / piv["hold"].std(ddof=1), "std_ratio_ci_lo": slo,
                     "std_ratio_ci_hi": shi})
    tab = pd.DataFrame(rows).sort_values("std_pnl")
    n_obs = len(piv)
    lines = ["# E7: advisor backtest on held-out real days", "",
             f"Generated by `experiments/e7_backtest.py`{' --quick' if quick else ''}. {len(tickers)} tickers "
             f"({', '.join(tickers)}), the last {n_days} full sessions each ({n_obs} ticker-days, "
             f"{df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}); about {POSITION_USD:,.0f} USD held at "
             f"the open, budget {B_MAX:,.0f} USD, Medium risk aversion, 5-minute decisions on real 1-minute prices. "
             "P&L in USD per ticker-day, from the open to the close, after costs. CIs: paired bootstrap over "
             "ticker-days (95%). Myopic MC: mean over 5 seeds (seed spread below).", "",
             tab.to_markdown(index=False, floatfmt=".4g"), "",
             "Myopic MC by seed (mean, std of daily P&L):", "", seeds_tab.to_markdown(floatfmt=".4g"), "",
             f"Mean half-spread estimate {df['half_spread_bp'].mean():.2f} bp; budget never exceeded "
             f"(max spent by any policy {df['spent'].max():.2f} of {B_MAX:,.0f} USD). USD spent on buys, "
             f"max over ticker-days: advisor {spent_max['advisor_dp_har']:.2f}, DP-GBM "
             f"{spent_max['dp_gbm_histvol']:.2f}, myopic MC {spent_max['myopic_mc']:.2f} (it buys when its "
             "256-path estimate of the next move happens to beat the cost).", "",
             f"Reading the P&L: the mean P&L of holding was {piv['hold'].mean():.1f} USD per ticker-day over this "
             f"window (the mean open-to-close log return was {df.loc[df['policy'] == 'hold', 'realized_oc'].mean():.5f}), "
             "so every policy that sells earlier gains on average here. With zero drift the advisor has no view on "
             "direction, so that gain is the window's drift, not skill. What the advisor is built to deliver is "
             f"the lower P&L dispersion (std ratio {tab.set_index('policy').loc['advisor_dp_har', 'std_ratio_vs_hold']:.3f}"
             f" of holding) at a cost of {df.loc[df['policy'] == 'advisor_dp_har', 'cost'].mean():.2f} USD per "
             "ticker-day. Almgren-Chriss and TWAP reduce risk further only because they sell the whole position "
             "by the close, which the advisor in hold mode does not have to do.", "",
             "Model error vs numerical error: every number here is a single real path per ticker-day, so the "
             "spread is market randomness, not simulation error; the DP policies are deterministic. The "
             "HAR vs GBM rows isolate the effect of the volatility model on the same paths."]
    t = tab.set_index("policy")
    lines += ["", f"The live app's rule: `advisor_live` acts only when the plan is worth more than {MIN_GAIN:.0f} USD over "
              f"holding to the close, and reaches a std ratio of {t.loc['advisor_live', 'std_ratio_vs_hold']:.3f}. "
              f"`advisor_step_rule`, the app's earlier rule, asked each single trade to gain {MIN_GAIN:.0f} USD over "
              f"waiting one interval; it traded on {t.loc['advisor_step_rule', 'days_with_a_trade']:.0%} of ticker-days "
              f"and only reached {t.loc['advisor_step_rule', 'std_ratio_vs_hold']:.3f}, because the plan sells in small steps."]
    if (OUT / "live_check.csv").exists():
        chk = pd.read_csv(OUT / "live_check.csv")
        lines += ["", f"Rollout check (`live_check.csv`): the app's own rollout advisor (2,048 paths in 8 randomizations) "
                  f"replayed on {len(chk)} of these ticker-days against the same rule on the exact DP values. Mean absolute "
                  f"P&L difference {(chk['pnl_rollout'] - chk['pnl_rule_on_dp']).abs().mean():.2f} USD (max "
                  f"{(chk['pnl_rollout'] - chk['pnl_rule_on_dp']).abs().max():.2f}), largest difference in shares held at "
                  f"any time {chk['max_abs_position_gap'].max()}."]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    acc = tab.set_index("policy").to_dict(orient="index")
    (OUT / "acceptance.json").write_text(json.dumps(acc, indent=2, default=float))
    (OUT / "config.json").write_text(json.dumps({"tickers": tickers, "n_days": n_days, "position_usd": POSITION_USD,
                                                 "B_max": B_MAX, "gamma": GAMMA, "eta": ETA, "dt": DT,
                                                 "quick": quick}, indent=2))


if __name__ == "__main__":
    main()
