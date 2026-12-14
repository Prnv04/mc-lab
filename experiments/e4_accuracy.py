"""E4: rolling out-of-sample forecast accuracy (PLAN.md Phase 3, steps 1-6).

For each development ticker and each of the last ~500 sessions, every model
forecasts the distribution of

* ``1d``: the close-to-close log return of the day, from data up to the previous close;
* ``rod_HHMM``: the log return from HH:MM to the close (10:00, 12:00, 14:00), from
  daily data up to the previous close plus today's bars up to HH:MM.

Models refit every 21 sessions on the preceding 2,500 days only. Forecasts are
Monte Carlo draws (``N_DRAWS`` per forecast, stratified) with zero drift. The
ensemble weights members by exponentially decayed inverse CRPS over the
previous 60 days.

Error reporting: ``numerical`` = std of each metric over the 5 Monte Carlo
seeds (simulation error); ``model`` = Diebold-Mariano tests against the GBM
historical-volatility benchmark on the days (model / forecast error).

The intraday shrinkage ``kappa`` is chosen on the first ``CALIB_SESSIONS``
sessions; every table reports the held-out sessions after that.

Outputs ``results/E4/``. Usage: ``python experiments/e4_accuracy.py [--quick]``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from mclab.config import universe  # noqa: E402
from mclab.eval import scoring  # noqa: E402
from mclab.models import intraday  # noqa: E402
from mclab.models.base import rolling_forecasts  # noqa: E402
from mclab.models.ensemble import crps_weights, mixture_samples  # noqa: E402
from mclab.models.fhs import FHS  # noqa: E402
from mclab.models.garch import Garch  # noqa: E402
from mclab.models.gbm import GBMHistVol  # noqa: E402
from mclab.models.har import HAR  # noqa: E402
from mclab.models.heston import HestonHist  # noqa: E402
from mclab.models.panel import daily_panel, five_minute_returns, load_bars  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "E4"
SEEDS = [0, 1, 2, 3, 4]
N_DRAWS = 2048
CALIB_SESSIONS = 125
TAUS = {"rod_1000": 30, "rod_1200": 150, "rod_1400": 270}
HORIZONS = ["1d", *TAUS]
KAPPAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, np.inf]
BENCH = "gbm_histvol"


def models() -> list:
    return [GBMHistVol(), Garch(), Garch(asym=True), FHS(), HAR(), HestonHist()]


def prepare(ticker: str) -> dict:
    """Member forecasts and intraday inputs for one ticker (no scoring yet)."""
    panel = daily_panel(ticker)
    bars = load_bars(ticker)
    days = pd.DatetimeIndex(sorted(bars["session"].unique()))
    days = days[days.isin(panel.index)]
    fc = {m.name: rolling_forecasts(m, panel, days) for m in models()}

    # intraday inputs (full sessions only; seasonality from earlier sessions only)
    msq = intraday.minute_sq_returns(bars)
    w = intraday.prior_weights(msq).reindex(days)
    r5 = five_minute_returns(bars).reindex(days)
    last = bars.groupby("session")["close"].last().reindex(days)
    close_at = bars.pivot_table(index="session", columns="minute", values="close").reindex(days)
    k_rv = ((panel["rv"].rolling(250).mean() / (panel["r_oc"] ** 2).rolling(250).mean()).shift(1)).reindex(days)
    y = {"1d": panel["r_cc"].reindex(days).to_numpy()}
    rv_so_far, wmat = {}, w.to_numpy()
    for h, tau in TAUS.items():
        y[h] = np.log(last.to_numpy() / close_at[tau - 1].to_numpy())
        rv_so_far[h] = (r5.iloc[:, : tau // 5] ** 2).sum(axis=1, min_count=tau // 5).to_numpy()
    full = w.notna().all(axis=1).to_numpy() & np.isfinite(k_rv.to_numpy())
    for h in TAUS:
        y[h] = np.where(full, y[h], np.nan)
    return {"ticker": ticker, "days": days, "fc": fc, "w": wmat, "k_rv": k_rv.to_numpy(), "y": y,
            "rv_so_far": rv_so_far}


def variances(P: dict, model: str, kappa: float) -> dict[str, np.ndarray]:
    f = P["fc"][model]
    out = {"1d": f["var_cc"].to_numpy()}
    for h, tau in TAUS.items():
        out[h] = intraday.rest_of_day_variance(f["var_oc"].to_numpy(), np.nan_to_num(P["w"]), tau,
                                               P["rv_so_far"][h], P["k_rv"], kappa)
    return out


def choose_kappa(prepared: list[dict]) -> tuple[float, pd.DataFrame]:
    """Kappa minimizing the mean Gaussian CRPS over the calibration sessions (all members, tickers, intraday horizons)."""
    rows = []
    for kappa in KAPPAS:
        vals = []
        for P in prepared:
            for m in P["fc"]:
                v = variances(P, m, kappa)
                for h in TAUS:
                    y, s = P["y"][h][:CALIB_SESSIONS], np.sqrt(v[h][:CALIB_SESSIONS])
                    ok = np.isfinite(y) & (s > 0)
                    z = y[ok] / s[ok]
                    vals.append(np.mean(s[ok] * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))))
        rows.append({"kappa": kappa, "mean_gauss_crps_x1e4": 1e4 * float(np.mean(vals))})
    t = pd.DataFrame(rows)
    return float(t.loc[t["mean_gauss_crps_x1e4"].idxmin(), "kappa"]), t


def calibration_shapes(prepared: list[dict], kappa: float) -> dict[tuple[str, str], np.ndarray]:
    """Sorted standardized outcomes ``y / sigma`` on the calibration sessions, pooled over tickers, per model and
    rest-of-day horizon (used instead of the daily innovation shape with ``--calib-shape``)."""
    out = {}
    for m in prepared[0]["fc"]:
        for h in TAUS:
            zs = []
            for P in prepared:
                y, v = P["y"][h][:CALIB_SESSIONS], variances(P, m, kappa)[h][:CALIB_SESSIONS]
                ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
                zs.append(y[ok] / np.sqrt(v[ok]))
            out[(m, h)] = np.sort(np.concatenate(zs))
    return out


def score_ticker(P: dict, kappa: float, seed: int, shapes: dict | None = None) -> pd.DataFrame:
    days, names = P["days"], list(P["fc"])
    nd = len(days)
    tick_off = sum(map(ord, P["ticker"])) * 1000
    eps = {}
    for j, m in enumerate(names):
        inn = P["fc"][m]["innovation"].to_numpy()
        eps[m] = np.stack([inn[i].sample(N_DRAWS, seed * 10_000_000 + tick_off + 100 * i + j) for i in range(nd)])
    rows = []
    for h in HORIZONS:
        y = P["y"][h]
        ok = np.isfinite(y)
        samples, crps_m = {}, {}
        for m in names:
            v = variances(P, m, kappa)[h]
            ok_m = ok & np.isfinite(v) & (v > 0)
            e = eps[m]
            if shapes is not None and h in TAUS:
                g = np.random.default_rng(seed * 7919 + tick_off + len(h))
                u = (np.arange(N_DRAWS)[None, :] + g.random((nd, 1))) / N_DRAWS  # stratified, shifted per day
                e = np.quantile(shapes[(m, h)], u)
            s = np.sqrt(np.where(ok_m, v, 1.0))[:, None] * e
            samples[m] = s
            c = np.full(nd, np.nan)
            c[ok_m] = scoring.crps(s[ok_m], y[ok_m])
            crps_m[m] = c
            rows.append(_rows(P["ticker"], h, m, days, ok_m, s, y, c, seed))
        members = [m for m in names if m != BENCH]
        ch = pd.DataFrame({m: crps_m[m] for m in members}, index=days)
        valid = ch.notna().all(axis=1).to_numpy()
        wts = crps_weights(ch[valid]).to_numpy()
        ens = np.full((nd, N_DRAWS), np.nan)
        ens[valid] = mixture_samples([samples[m][valid] for m in members], wts)
        c = np.full(nd, np.nan)
        c[valid] = scoring.crps(ens[valid], y[valid])
        rows.append(_rows(P["ticker"], h, "ensemble", days, valid, ens, y, c, seed,
                          weights=pd.DataFrame(wts, columns=members, index=days[valid])))
    return pd.concat(rows, ignore_index=True)


def _rows(ticker, h, m, days, ok, s, y, c, seed, weights=None) -> pd.DataFrame:
    d = pd.DataFrame({"seed": seed, "ticker": ticker, "horizon": h, "model": m, "date": days[ok],
                      "y": y[ok], "crps": c[ok], "log_score": scoring.log_score(s[ok], y[ok]),
                      "pit": scoring.pit(s[ok], y[ok]), "sigma": s[ok].std(axis=1)})
    if weights is not None:
        d = d.merge(weights.add_prefix("w_"), left_on="date", right_index=True, how="left")
    return d


def summarize(sc: pd.DataFrame, heldout_from: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    h = sc[sc["date"] >= heldout_from].copy()
    for lv in (0.5, 0.8, 0.95):
        h[f"cov{int(lv * 100)}"] = scoring.covered(h["pit"].to_numpy(), lv)
    per_seed = h.groupby(["horizon", "model", "seed"]).agg(
        crps=("crps", "mean"), log_score=("log_score", "mean"),
        cov50=("cov50", "mean"), cov80=("cov80", "mean"), cov95=("cov95", "mean"))
    g = per_seed.groupby(["horizon", "model"])
    summ = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_numerical_sd"))
    summ["n_forecasts"] = h[h["seed"] == SEEDS[0]].groupby(["horizon", "model"]).size()
    # model error: DM on the day series (losses averaged over seeds and tickers) against the benchmark
    daily = h.groupby(["horizon", "model", "date"])["crps"].mean().unstack("model")
    pits = h[h["seed"] == SEEDS[0]]
    for (hz, m), _ in summ.iterrows():
        d = daily.loc[hz].dropna(subset=[m, BENCH])
        dm = scoring.diebold_mariano(d[m].to_numpy(), d[BENCH].to_numpy())
        summ.loc[(hz, m), "dm_stat_vs_gbm"] = dm["stat"]
        summ.loc[(hz, m), "dm_p_vs_gbm"] = dm["p"]
        u = scoring.pit_uniformity(pits[(pits["horizon"] == hz) & (pits["model"] == m)]["pit"].to_numpy())
        summ.loc[(hz, m), "pit_chi2_p"] = u["chi2_p"]
        summ.loc[(hz, m), "pit_ks"] = u["ks"]
    accept = {}
    for hz in HORIZONS:
        s = summ.loc[hz]
        best = s["crps_mean"].idxmin()
        c80 = float(s.loc[best, "cov80_mean"])
        accept[hz] = {"best_model": best, "crps_x1e4": 1e4 * float(s.loc[best, "crps_mean"]), "cov80": c80,
                      "cov80_in_75_85": bool(0.75 <= c80 <= 0.85), "pit_ks": float(s.loc[best, "pit_ks"]),
                      "pit_chi2_p": float(s.loc[best, "pit_chi2_p"])}
    return summ, accept


def per_ticker_coverage(sc: pd.DataFrame, heldout_from: pd.Timestamp) -> pd.DataFrame:
    h = sc[(sc["date"] >= heldout_from)].copy()
    h["cov80"] = scoring.covered(h["pit"].to_numpy(), 0.8)
    return h.groupby(["horizon", "model", "ticker"])["cov80"].mean().unstack("ticker")


def fmt_table(summ: pd.DataFrame) -> str:
    t = pd.DataFrame(index=summ.index)
    t["CRPS x1e4"] = [f"{1e4 * a:.3f} +/- {1e4 * b:.3f}" for a, b in zip(summ["crps_mean"], summ["crps_numerical_sd"], strict=True)]
    t["log score"] = [f"{a:.3f} +/- {b:.3f}" for a, b in zip(summ["log_score_mean"], summ["log_score_numerical_sd"], strict=True)]
    for c in ("cov50", "cov80", "cov95"):
        t[c] = [f"{a:.3f}" for a in summ[f"{c}_mean"]]
    t["PIT KS"] = summ["pit_ks"].map("{:.3f}".format)
    t["PIT chi2 p"] = summ["pit_chi2_p"].map("{:.3g}".format)
    t["DM vs GBM (p)"] = [f"{a:+.2f} ({b:.3g})" for a, b in zip(summ["dm_stat_vs_gbm"], summ["dm_p_vs_gbm"], strict=True)]
    t["n"] = summ["n_forecasts"].astype(int)
    return t.to_markdown()


def pit_figure(sc: pd.DataFrame, heldout_from: pd.Timestamp, accept: dict) -> None:
    h = sc[(sc["date"] >= heldout_from) & (sc["seed"] == SEEDS[0])]
    fig, axes = plt.subplots(2, len(HORIZONS), figsize=(3.2 * len(HORIZONS), 5.2), sharey=True)
    for j, hz in enumerate(HORIZONS):
        for i, m in enumerate([accept[hz]["best_model"], BENCH]):
            ax = axes[i, j]
            p = h[(h["horizon"] == hz) & (h["model"] == m)]["pit"]
            ax.hist(p, bins=10, range=(0, 1), density=True, color="#4C72B0" if i == 0 else "#999999", edgecolor="white")
            ax.axhline(1.0, color="k", lw=0.8, ls="--")
            ax.set_title(f"{hz}: {m}", fontsize=8)
            ax.set_xlim(0, 1)
    axes[0, 0].set_ylabel("density (best model)")
    axes[1, 0].set_ylabel("density (GBM benchmark)")
    fig.suptitle("PIT histograms, held-out sessions, 6 tickers (flat = calibrated)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "pit_histograms.png", dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 tickers, 2 seeds")
    ap.add_argument("--calib-shape", action="store_true",
                    help="rest-of-day horizons use the calibration-session shape; writes results/E4_shape/")
    a = ap.parse_args()
    global SEEDS, OUT
    if a.calib_shape:
        OUT = OUT.parent / "E4_shape"
    tickers = universe("dev")
    if a.quick:
        tickers, SEEDS = tickers[:2], SEEDS[:2]
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    prepared = []
    for tk in tickers:
        prepared.append(prepare(tk))
        print(f"prepared {tk} ({time.perf_counter() - t0:.0f}s)", flush=True)
    kappa, ktab = choose_kappa(prepared)
    shapes = calibration_shapes(prepared, kappa) if a.calib_shape else None
    heldout_from = prepared[0]["days"][CALIB_SESSIONS]
    print(f"kappa = {kappa}; held-out from {heldout_from.date()}", flush=True)
    parts = []
    for seed in SEEDS:
        for P in prepared:
            parts.append(score_ticker(P, kappa, seed, shapes))
        print(f"seed {seed} scored ({time.perf_counter() - t0:.0f}s)", flush=True)
    sc = pd.concat(parts, ignore_index=True)
    summ, accept = summarize(sc, heldout_from)

    keep = ["horizon", "model", "ticker", "date", "y", "crps", "log_score", "pit", "sigma"]
    daily = sc.groupby(["horizon", "model", "ticker", "date"], as_index=False)[keep[4:]].mean()
    daily.to_parquet(OUT / "daily_scores.parquet", index=False)
    wcols = [c for c in sc.columns if c.startswith("w_")]
    sc[sc["model"] == "ensemble"].groupby(["horizon", "ticker", "date"])[wcols].mean().reset_index().to_parquet(
        OUT / "ensemble_weights.parquet", index=False)
    summ.to_csv(OUT / "summary_heldout.csv")
    ktab.to_csv(OUT / "kappa_selection.csv", index=False)
    cov = per_ticker_coverage(sc, heldout_from)
    cov.to_csv(OUT / "coverage80_by_ticker.csv")
    pit_figure(sc, heldout_from, accept)
    cfg = {"tickers": tickers, "seeds": SEEDS, "n_draws": N_DRAWS, "calib_sessions": CALIB_SESSIONS,
           "heldout_from": str(heldout_from.date()), "last_day": str(prepared[0]["days"][-1].date()),
           "kappa": kappa, "refit_every": 21, "train_window": 2500, "quick": a.quick,
           "calib_shape": a.calib_shape}
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (OUT / "acceptance.json").write_text(json.dumps(accept, indent=2) + "\n")
    md = [f"# E4: forecast accuracy (held-out {cfg['heldout_from']} to {cfg['last_day']}, {len(tickers)} tickers)\n",
          f"Generated by `experiments/e4_accuracy.py`. {N_DRAWS} Monte Carlo draws per forecast; mean +/- std over "
          f"seeds {SEEDS} (the +/- is numerical error only). Model error: Diebold-Mariano statistic on daily CRPS "
          f"against `{BENCH}` (negative = better than GBM), Newey-West variance. Intraday shrinkage kappa = {kappa} "
          f"(chosen on the first {CALIB_SESSIONS} sessions, `kappa_selection.csv`). Zero drift."
          + (" Rest-of-day horizons: innovation shape = empirical standardized outcomes of the calibration "
             "sessions (pooled over tickers, per model and horizon) instead of the daily shape." if a.calib_shape
             else "") + "\n",
          "## Acceptance (best model by CRPS per horizon)\n",
          pd.DataFrame(accept).T.to_markdown() + "\n", "## All models\n", fmt_table(summ) + "\n",
          "## 80% coverage by ticker\n", cov.round(3).to_markdown() + "\n",
          "![PIT histograms](pit_histograms.png)\n"]
    (OUT / "summary.md").write_text("\n".join(md))
    print(pd.DataFrame(accept).T.to_string())
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
