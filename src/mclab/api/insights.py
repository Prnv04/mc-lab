"""Read-only views for the full UI (Phase 7b): market overview, VIX, options, yesterday's forecast, P&L outlook.

Nothing here looks ahead of the session on screen: the market overview and the VIX
use only sessions that were complete before it. The options view is the exception
and says so: it is priced at the date of its stored snapshot.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from mclab.api import daymodel
from mclab.api.market import Market, ReplayClock
from mclab.api.services import ADV, AdvisorSession, forecast
from mclab.config import path
from mclab.mc.analytic import bs_price
from mclab.mc.rng import sobol_normals
from mclab.rl.env import State, simulate
from mclab.rl.rollout_advisor import live_rule
from mclab.vr.greeks_aad import aad_greeks
from mclab.vr.problems import GBMProblem

VOL_WINDOW = 63
Z90 = float(norm.ppf(0.95))


# --------------------------------------------------------------------------- market and VIX

@lru_cache(maxsize=2)
def _market_daily(index: str) -> pd.DataFrame:
    f = path("data_raw") / "yfinance" / "daily_market" / f"{index}.parquet"
    if not f.exists():
        raise FileNotFoundError(f"no market data: run python -m mclab.data.download --market-daily {index}")
    return pd.read_parquet(f, columns=["symbol", "date", "close", "volume"]).sort_values(["symbol", "date"])


def market_overview(session: pd.Timestamp, index: str = "sp100", live: Market | None = None) -> dict[str, Any]:
    """Day change, size and model range per stock from the last session completed before ``session``.

    With ``live`` snapshots: today's prices, and the range and P(up on the day) at today's close.
    """
    d = _market_daily(index)
    d = d[d["date"] < pd.Timestamp(session)]
    asof = d["date"].max()
    names = pd.read_csv(sorted(path("universe_dir").glob(f"{index}_*.csv"))[-1]).set_index("symbol")
    rows = []
    for sym, g in d.groupby("symbol"):
        if len(g) <= VOL_WINDOW or g["date"].iloc[-1] != asof:
            continue
        c = g["close"].to_numpy()
        sig = float(np.sqrt(np.mean(np.diff(np.log(c[-(VOL_WINDOW + 1):])) ** 2)))
        info = names.loc[sym] if sym in names.index else {"name": sym, "sector": "Other"}
        rows.append({"symbol": sym, "name": info["name"], "sector": info["sector"], "close": float(c[-1]),
                     "change_pct": float(c[-1] / c[-2] - 1.0),
                     "dollar_volume": float((g["close"] * g["volume"]).tail(20).mean()),
                     "vol_annual": sig * math.sqrt(252.0),
                     # zero-drift price: log return N(-sig^2/2, sig^2)
                     "p_up": float(norm.cdf(-0.5 * sig)),
                     "lo90": float(c[-1] * math.exp(-0.5 * sig**2 - Z90 * sig)),
                     "hi90": float(c[-1] * math.exp(-0.5 * sig**2 + Z90 * sig))})
    snaps = dict(live.snapshots) if live is not None and live.is_open() else {}
    if snaps:
        left = max(1.0 - live.minute() / live.session_minutes(), 1e-6)
        for r in rows:
            s = snaps.get(r["symbol"])
            if s is None:
                r["live"] = False
                continue
            v = (r["vol_annual"] ** 2 / 252.0) * left
            px, prev = s["price"], s["prev_close"]
            r.update(live=True, close=px, change_pct=px / prev - 1.0,
                     p_up=float(norm.cdf((math.log(px / prev) - 0.5 * v) / math.sqrt(v))),
                     lo90=px * math.exp(-0.5 * v - Z90 * math.sqrt(v)), hi90=px * math.exp(-0.5 * v + Z90 * math.sqrt(v)))
        return {"index": index, "asof": str(asof.date()), "live_at": live.snapshots_at.isoformat(), "rows": rows,
                "size_by": "20-day average dollar volume",
                "model": f"zero-drift GBM to today's close, {VOL_WINDOW}-day volatility spread evenly over the session"}
    return {"index": index, "asof": str(asof.date()), "rows": rows, "size_by": "20-day average dollar volume",
            "model": f"zero-drift GBM with {VOL_WINDOW}-day volatility, one session ahead"}


def clear_caches() -> None:
    for f in (_market_daily, options_view, yesterday):
        f.cache_clear()


def regime(vix: float) -> str:
    return "calm" if vix < 15 else "normal" if vix <= 25 else "stressed"


def vix_view(session: pd.Timestamp) -> dict[str, Any]:
    v = pd.read_parquet(path("data_processed") / "vix.parquet")
    v = v[v["date"] < pd.Timestamp(session)].dropna(subset=["vix"])
    last, year = v.iloc[-1], v.tail(252)
    val = {k: (None if pd.isna(last[k]) else float(last[k])) for k in ("vix9d", "vix", "vix3m")}
    return {"asof": str(last["date"].date()), **val, "regime": regime(val["vix"]),
            "percentile_1y": float((year["vix"] <= val["vix"]).mean()),
            "inverted": bool(val["vix3m"] is not None and val["vix"] > val["vix3m"]),
            "implied_daily_move": val["vix"] / 100.0 / math.sqrt(252.0),
            "history": [{"date": str(a.date()), "vix": float(b)} for a, b in zip(year["date"], year["vix"], strict=True)]}


# --------------------------------------------------------------------------- options

def _snapshot(ticker: str) -> tuple[pd.DataFrame, pd.Timestamp]:
    files = sorted((path("data_raw") / "yfinance" / "options" / f"symbol={ticker}").glob("snapshot=*.parquet"))
    if not files:
        raise FileNotFoundError(f"no stored option chain for {ticker}")
    return pd.read_parquet(files[-1]), pd.Timestamp(files[-1].stem.split("=")[1])


@lru_cache(maxsize=64)
def options_view(ticker: str, expiry: str | None = None, kind: str = "call", n_strikes: int = 9,
                 n_paths: int = 2**15) -> dict[str, Any]:
    """MC, Black-Scholes and market prices near the money.

    MC minus Black-Scholes (same model and volatility) is simulation error; market minus
    model is model error: the two are never mixed.
    """
    d, snap = _snapshot(ticker)
    d = d[d["type"] == kind].copy()
    d["expiry"] = pd.to_datetime(d["expiry"])
    exps = sorted(e for e in d["expiry"].unique() if (e - snap).days >= 4)
    if not exps:
        raise ValueError(f"no usable expiry for {ticker}")
    exp = pd.Timestamp(expiry) if expiry else exps[0]
    if exp not in exps:
        raise ValueError(f"expiry must be one of {[str(e.date()) for e in exps]}")
    p = daymodel.panel(ticker)
    hist = p[p.index <= snap]
    spot = float(hist["close"].iloc[-1])
    di = daymodel.day_inputs(ticker, snap + pd.Timedelta(days=1))
    sigma = math.sqrt(252.0 * float(np.mean([m["var_cc"] for m in di.members.values()])))
    rates = pd.read_parquet(path("data_processed") / "rates.parquet").dropna(subset=["DGS3MO"])
    r = float(rates.loc[rates["date"] <= snap, "DGS3MO"].iloc[-1]) / 100.0
    T = (exp - snap).days / 365.0
    c = d[(d["expiry"] == exp) & (d["bid"] > 0) & (d["ask"] >= d["bid"])]
    c = c.assign(dist=(c["strike"] - spot).abs()).nsmallest(n_strikes, "dist").sort_values("strike")
    rows = []
    for j, o in enumerate(c.itertuples()):
        K = float(o.strike)
        g = aad_greeks(GBMProblem("chain", kind, K, spot, r, sigma, T), n_paths, 100 + j)
        bs = bs_price(spot, K, T, r, sigma, kind=kind)
        mc, se = float(g["price"].mean()), float(g["price"].std(ddof=1) / math.sqrt(len(g["price"])))
        mid = 0.5 * (o.bid + o.ask)
        rows.append({"strike": K, "bid": float(o.bid), "ask": float(o.ask), "mid": float(mid), "mc": mc, "mc_se": se,
                     "bs": bs, "model_error": float(mid - bs), "delta": float(g["delta"].mean()),
                     "vega_per_pt": float(g["vega"].mean()) / 100.0, "market_iv": float(o.impliedVolatility)})
    return {"ticker": ticker, "snapshot": str(snap.date()), "spot": spot, "spot_date": str(hist.index[-1].date()),
            "expiry": str(exp.date()), "expiries": [str(pd.Timestamp(e).date()) for e in exps], "kind": kind,
            "sigma": sigma, "rate": r, "T_years": T, "n_paths": n_paths, "rows": rows,
            "notes": ["model volatility: equal-weight average of the three forecast models' next-day variance, held flat",
                      "European exercise, no dividends; listed stock options are American",
                      "priced at the stored snapshot, not at the replay clock"]}


# --------------------------------------------------------------------------- yesterday's forecast

@lru_cache(maxsize=64)
def yesterday(ticker: str, session: pd.Timestamp) -> dict[str, Any]:
    """The previous session's forecast, rebuilt as of its open, against what then happened."""
    s = daymodel.sessions(ticker)
    prev = s[s < pd.Timestamp(session)][-1]
    clock = ReplayClock(prev, start_minute=0.0)
    clock.pause()
    fc = forecast(Market(clock), ticker, "eod")
    b = daymodel.full_bars(ticker)
    b = b[b["session"] == prev]
    close = float(b["close"].iloc[-1])
    q = {k: fc["fan"][-1][k] for k in ("p5", "p25", "p50", "p75", "p95")}
    path5 = [{"minute": 0, "price": float(b["open"].iloc[0])}] + [
        {"minute": int(m) + 1, "price": float(c)} for m, c in zip(b["minute"], b["close"], strict=True) if (m + 1) % 5 == 0]
    return {"ticker": ticker, "session": str(prev.date()), "fan": fc["fan"], "realized": path5, "close": close,
            "quantiles": q, "inside_90": bool(q["p5"] <= close <= q["p95"]),
            "inside_50": bool(q["p25"] <= close <= q["p75"])}


# --------------------------------------------------------------------------- advisor outlook

def pnl_outlook(sess: AdvisorSession, market: Market, n: int = 4096, bins: int = 40) -> dict[str, Any]:
    """Simulated P&L from now to the close: follow the app's advice (its own rule) vs hold, on the same paths."""
    if market.session() != sess.session:
        raise ValueError("this advisor session was for another day")
    with sess.lock:
        q, b, spent = sess.q, sess.b, sess.spent
        t = max(int(market.minute() // sess.dt), sess.last_t + 1)
    if t >= sess.day.n:
        raise ValueError("The last suggestion of the day has been made, so there is nothing left to simulate.")
    S = market.last_price(sess.settings.ticker)[0]
    z = sobol_normals(n, sess.day.n - t, 17)

    def hold(st, spec, day):
        return np.zeros(len(st.q), dtype=np.int64)

    out = {}
    for name, pol in (("follow", live_rule(sess.dp, float(ADV["min_gain_usd"]))), ("hold", hold)):
        st = State(t, np.full(n, S), np.full(n, q, dtype=np.int64), np.full(n, float(b)), sess.S_open,
                   np.full(n, float(spent)), np.zeros(n))
        out[name] = simulate(sess.spec, sess.day, pol, z, st=st)["pnl"]
    lo, hi = np.quantile(np.concatenate(list(out.values())), [0.002, 0.998])
    if hi - lo < 1e-6:
        lo, hi = lo - 1.0, hi + 1.0
    edges = np.linspace(lo, hi, bins + 1)
    res: dict[str, Any] = {"session_id": sess.id, "from_minute": t * sess.dt, "n_paths": n, "edges": edges.tolist()}
    for name, x in out.items():
        tail = np.sort(x)[: max(int(0.05 * n), 1)]
        res[name] = {"counts": np.histogram(np.clip(x, lo, hi), edges)[0].tolist(), "mean": float(x.mean()),
                     "std": float(x.std(ddof=1)), "p5": float(np.quantile(x, 0.05)), "p95": float(np.quantile(x, 0.95)),
                     "es95": float(tail.mean())}
    return res


# --------------------------------------------------------------------------- settings

def key_status() -> dict[str, Any]:
    """Whether each key is set. Values are never read out, not even in part."""
    return {"alpaca_market_data": bool(os.environ.get("ALPACA_API_KEY") and os.environ.get("ALPACA_SECRET_KEY"))}
