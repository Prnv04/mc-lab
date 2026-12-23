"""Forecasts, advisor sessions and the VR lab race, independent of the web layer.

All numbers are model outputs with their numerical (simulation) error and model
spread reported separately; nothing here is a certain forecast, and nothing here
ever places an order: the advisor only advises.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

import numpy as np
import pandas as pd

from mclab.api import daymodel, nyse
from mclab.api.db import DB
from mclab.api.market import Market, five_minute_rv
from mclab.config import load_config
from mclab.models import intraday
from mclab.models.base import Innovation
from mclab.models.forecast import LEVELS, build_forecast
from mclab.rl import dp_solver
from mclab.rl.costs import CostModel
from mclab.rl.env import Spec, State, default_cap, lam_from_gamma, project
from mclab.rl.market import Day
from mclab.rl.rollout_advisor import advise

log = logging.getLogger(__name__)
CFG = load_config()
ADV = CFG["advisor"]
HORIZON_DAYS = {"eod": 0, "1d": 1, "1w": 5, "1m": 21}
FAN_LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)
DISCLAIMER = "Model-based suggestion, not financial advice; no order is ever placed."
MAX_PER_USER, MAX_RUNNING = 6, 24  # advisor sessions at once (each update takes a few seconds of CPU)
RESUME_RETRY_S = 30.0
MAX_LEVELS = 1500  # share levels in the solver at 5-minute decisions (about 15 s); larger positions trade in lots


# --------------------------------------------------------------------------- forecasts

def k_rv(symbol: str, session: pd.Timestamp) -> float:
    """Ratio of 5-minute RV to squared open-to-close returns over the previous 250 days (as in E4)."""
    p = daymodel.panel(symbol)
    h = p[p.index < session].tail(250)
    return float(h["rv"].mean() / (h["r_oc"] ** 2).mean())


def rest_of_today(di: daymodel.DayInputs, tau: int, rv5: float, kr: float) -> dict[str, float]:
    """Variance of ``log(close / S_now)`` per member, with intraday shrinkage."""
    out = {}
    for m, v in di.members.items():
        out[m] = float(intraday.rest_of_day_variance(np.array([v["var_oc"]]), di.minute_weights[None, :], tau,
                                                     np.array([rv5]), np.array([kr]), daymodel.KAPPA)[0])
    return out


def next_day_inputs(market: Market, ticker: str, di: daymodel.DayInputs) -> tuple[daymodel.DayInputs, str | None]:
    """Inputs for the days after the session on screen. Once it has ended, the forecast learns from it too."""
    session = di.session
    if not market.finished():
        return di, None
    if session in daymodel.sessions(ticker):
        return daymodel.day_inputs(ticker, nyse.following(session, 1)[0]), "the forecast includes the session that just ended"
    why = "half days are left out of the history" if len(di.minute_weights) < daymodel.SESSION_MINUTES else "it is not stored yet"
    return di, f"the forecast does not include the session that just ended: {why}"


def _innovation(di: daymodel.DayInputs, m: str, n_days: int) -> Innovation:
    # sums of several days' shocks are close to normal; one day keeps the member's own shape
    return di.innovations[m] if n_days <= 1 else Innovation("normal")


def forecast(market: Market, ticker: str, horizon: str = "eod", model: str = "ensemble", n: int = 8192,
             seed: int = 0) -> dict[str, Any]:
    if horizon not in HORIZON_DAYS:
        raise ValueError(f"horizon must be one of {list(HORIZON_DAYS)}")
    market.ensure(ticker)
    session = market.session()
    di = daymodel.day_inputs(ticker, session)
    n_min = len(di.minute_weights)  # 390, or 210 on a half day
    tau = min(int(math.floor(market.minute())), n_min)
    bars = market.bars(ticker)
    S, price_src = market.last_price(ticker)
    kr = k_rv(ticker, session)
    nd = HORIZON_DAYS[horizon]
    rod = rest_of_today(di, tau, five_minute_rv(bars), kr)
    later, learned = next_day_inputs(market, ticker, di) if nd else (di, None)
    daily = later.next_days(nyse.following(session, nd)) if nd else {m: np.zeros(0) for m in rod}
    var = {m: rod[m] + float(daily[m].sum()) for m in rod}
    names = list(var) if model == "ensemble" else [model]
    if any(m not in var for m in names):
        raise ValueError(f"model must be 'ensemble' or one of {list(var)}")
    weights = {m: 1.0 / len(names) for m in names}
    notes = [*di.notes, *([learned] if learned else [])]
    if model == "ensemble":
        notes.append("ensemble: equal weights over HAR-RV-IV, GJR-GARCH-t and GBM (63-day volatility)")
    if nd > 1:
        notes.append(f"{horizon}: today's remaining variance plus {nd} days at the next-day forecast "
                     "(flat term structure), normal shocks")
    if tau >= n_min and horizon == "eod":
        notes.append("the session is over: the close is known")
    if all(v <= 0 for v in var.values()):
        var = {m: 1e-16 for m in var}
    fc = build_forecast(ticker, f"{session.date()} minute {tau}", horizon,
                        {m: (max(var[m], 1e-16), _innovation(later, m, nd)) for m in names}, weights, n=n, seed=seed)
    fc.notes.extend(notes)

    # fan: quantiles of the price over time, from one set of standardized draws per member
    if nd == 0:
        w = di.minute_weights
        grid = np.arange(tau, n_min + 1, 5)
        if grid[-1] != n_min:
            grid = np.append(grid, n_min)
        w_rem = max(w[tau:].sum(), 1e-12)
        share = np.array([w[tau:g].sum() / w_rem for g in grid])
        labels = [f"minute {int(g)}" for g in grid]
    else:
        share = None
        labels = ["now"] + [f"day {d}" for d in range(1, nd + 1)]
    per = n // len(names)
    fan = []
    eps = {m: _innovation(later, m, nd).sample(per, seed + 31 * j) for j, m in enumerate(names)}
    for i in range(len(labels)):
        if share is not None:
            draws = np.concatenate([np.sqrt(var[m] * share[i]) * eps[m] for m in names])
        else:
            v_i = {m: rod[m] + float(daily[m][:i].sum()) if i > 0 else 0.0 for m in names}
            draws = np.concatenate([np.sqrt(v_i[m]) * eps[m] for m in names])
        fan.append({"t": labels[i], **{f"p{int(lv * 100)}": float(S * np.exp(np.quantile(draws, lv)))
                                      for lv in FAN_LEVELS}})
    terminal = S * np.exp(np.concatenate([np.sqrt(var[m]) * eps[m] for m in names]))
    counts, edges = np.histogram(terminal, bins=50)

    st, se, sp = fc.stats, fc.numerical_se, fc.model_spread
    price_q = {f"q{lv:g}": S * math.exp(st[f"q{lv:g}"]) for lv in LEVELS}
    return {
        "ticker": ticker, "mode": market.mode, "session": str(session.date()), "minute": tau,
        "price": S, "price_source": price_src, "horizon": horizon, "model": model,
        "stats": st, "price_quantiles": price_q,
        "p_up": st["p_up"],
        # losses in dollars: the statistics are log returns, so the VaR is the distance to the 5% price
        "var95_usd_per_share": -S * math.expm1(-st["var95"]), "es95_usd_per_share": -S * math.expm1(-st["es95"]),
        "numerical_se": se, "model_spread": sp,
        # badge: errors of the 5% and 95% price bounds (the median is the current price under zero drift)
        "error_badge": {"simulation_error_usd": S * max(se.get("q0.05", 0.0), se.get("q0.95", 0.0)),
                        "model_uncertainty_usd": S * max(sp.get("q0.05", 0.0), sp.get("q0.95", 0.0)),
                        "on": "5% and 95% price bounds"},
        "weights": fc.weights, "n_draws": fc.n_draws, "notes": fc.notes,
        "fan": fan, "histogram": {"edges": edges.tolist(), "counts": counts.tolist()},
        "member_variance": var,
    }


# --------------------------------------------------------------------------- advisor

@dataclass
class AdvisorSettings:
    ticker: str
    shares: int
    budget_usd: float
    interval_min: int = 5
    eod_mode: Literal["hold", "flat"] = "hold"
    flat_target: Literal["zero", "initial"] = "zero"
    risk: Literal["low", "medium", "high"] = "medium"
    allow_short: bool = False
    max_shares_per_trade: int | None = None

    def validate(self) -> None:
        if self.shares < 0:
            raise ValueError("shares must be 0 or more")
        if not (self.budget_usd >= 0 and math.isfinite(self.budget_usd)):
            raise ValueError("budget_usd must be a finite number, 0 or more")
        if self.interval_min not in (1, 2, 3, 4, 5):
            raise ValueError("interval_min must be 1 to 5")
        if self.allow_short:
            raise ValueError("short selling is not supported yet: the exact solver keeps holdings at 0 or more")
        if self.max_shares_per_trade is not None and self.max_shares_per_trade < 1:
            raise ValueError("max_shares_per_trade must be at least 1")


@dataclass
class AdvisorSession:
    id: str
    settings: AdvisorSettings
    session: pd.Timestamp
    mode: str
    spec: Spec
    day: Day
    dp: dp_solver.DPSolution
    S_open: float
    q: int
    b: float
    spent: float = 0.0
    last_t: int = -1
    ended: dict[str, Any] | None = None  # the closing message, once the session is over
    history: list[dict] = field(default_factory=list)
    closed: bool = False
    user_id: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def dt(self) -> int:
        return self.settings.interval_min


def build_day(di: daymodel.DayInputs, S0: float, dt: int) -> Day:
    # the last interval also takes the minutes left over when dt does not divide the session (4-minute intervals)
    n = len(di.minute_weights) // dt
    starts = np.arange(n) * dt
    w = np.add.reduceat(di.minute_weights, starts)
    w = w / w.sum()
    vol = np.add.reduceat(di.minute_volume, starts)
    return Day(S0=S0, var=di.members["har_rv_iv"]["var_oc"] * w, volume=np.maximum(vol, 1.0), mu=np.zeros(n))


def lot_size(q0: int, B_max: float, day: Day) -> int:
    """1 share unless position plus budget is too large for a share-by-share solution in a few seconds."""
    S_min = day.S0 * math.exp(-4.0 * day.sigma_day)
    levels = q0 + B_max / S_min
    return max(1, math.ceil(levels * day.n / (MAX_LEVELS * 78)))


def make_spec(s: AdvisorSettings, day: Day, half_spread: float) -> Spec:
    S0 = day.S0
    gamma = float(ADV["risk_gamma"][s.risk])
    cap = s.max_shares_per_trade or default_cap(s.shares, s.budget_usd, S0)
    costs = CostModel(half_spread=half_spread, eta=float(ADV["impact_eta"]), fee=float(ADV["fee_per_share"]))
    target = 0 if s.flat_target == "zero" else s.shares
    lot = lot_size(s.shares, float(s.budget_usd), day)
    if lot > cap:
        raise ValueError(f"a position of this size is planned in lots of {lot:,} shares, so the most shares per trade "
                         f"must be at least {lot:,}")
    return Spec(q0=s.shares, lot=lot, B_max=float(s.budget_usd), cap=int(cap), lam=lam_from_gamma(gamma, s.shares, s.budget_usd, S0),
                costs=costs, mode=s.eod_mode, target=target, recycle=bool(ADV.get("recycle_sale_proceeds", False)))


class Advisor:
    """Advisor sessions: each holds an exact DP base policy and gives rollout advice at its decision times."""

    def __init__(self, market: Market, db: DB, n_paths: int = 2048, n_rep: int = 8) -> None:
        self.market, self.db = market, db
        self.sessions: dict[str, AdvisorSession] = {}
        self.n_paths, self.n_rep = n_paths, n_rep
        self.resume_lock = threading.Lock()
        self.resumed_for: pd.Timestamp | None = None
        self.resume_after = 0.0

    def create(self, s: AdvisorSettings, user_id: int = 0) -> AdvisorSession:
        s.validate()
        running = [x for x in list(self.sessions.values()) if not x.closed and x.session == self.market.session()]
        if sum(x.user_id == user_id for x in running) >= MAX_PER_USER:
            raise ValueError(f"you already have {MAX_PER_USER} advisor sessions running; stop one first")
        if len(running) >= MAX_RUNNING:
            raise ValueError("the server is running as many advisor sessions as it can; try again later")
        if not self.market.is_open():
            nxt = nyse.next_open()
            raise ValueError(f"the market is closed; the advisor starts again at the next open ({nxt.strftime('%a %b %d, %H:%M')} New York)")
        self.market.ensure(s.ticker)
        fresh = self.market.freshness(s.ticker)
        if fresh["stale"]:
            raise ValueError(f"live prices are not current, so the advisor cannot start: {fresh['reason']}")
        session = self.market.session()
        S_open = self.market.open_price(s.ticker) or self.market.last_price(s.ticker)[0]
        sess = self._solve(uuid.uuid4().hex[:12], s, session, S_open, user_id)
        spec = sess.spec
        for old in [k for k, x in list(self.sessions.items()) if x.session != session]:
            del self.sessions[old]  # other days' sessions hold large tables; their advice stays in the log
        self.sessions[sess.id] = sess
        self.db.add_session(sess.id, pd.Timestamp.now().isoformat(), sess.mode, str(session.date()), s.ticker,
                            {**s.__dict__, "half_spread": spec.costs.half_spread, "S_open": S_open, "lam": spec.lam,
                             "cap": spec.cap}, user_id)
        self._save(sess)
        return sess

    def _solve(self, sid: str, s: AdvisorSettings, session: pd.Timestamp, S_open: float, user_id: int) -> AdvisorSession:
        di = daymodel.day_inputs(s.ticker, session)
        day = build_day(di, S_open, s.interval_min)
        spec = make_spec(s, day, di.half_spread)
        return AdvisorSession(sid, s, session, self.market.mode, spec, day, dp_solver.solve(spec, day, nb=3), S_open,
                              q=s.shares, b=float(s.budget_usd), user_id=user_id)

    def _save(self, sess: AdvisorSession) -> None:
        self.db.save_state(sess.id, {"q": sess.q, "b": sess.b, "spent": sess.spent, "last_t": sess.last_t})

    def stop(self, sid: str) -> None:
        self.db.stop_session(sid)
        self.sessions.pop(sid, None)

    def resume(self) -> int:
        """After a server restart during live trading hours: carry on with today's sessions.

        Holdings, the budget left and past advice come from the log; the policy is solved again. (A replay
        restarts its clock, so its sessions are not resumed.) Failures are tried again after 30 seconds.
        """
        if self.market.mode != "live" or not self.market.is_open() or self.resumed_for == self.market.session():
            return 0
        with self.resume_lock:
            session = self.market.session()
            if self.resumed_for == session or time.monotonic() < self.resume_after:
                return 0
            n, failed = 0, 0
            for row in self.db.resumable(str(session.date())):
                if row["id"] in self.sessions:
                    continue
                try:
                    s = AdvisorSettings(**{f.name: row["settings"][f.name] for f in fields(AdvisorSettings)})
                    self.market.ensure(s.ticker)
                    sess = self._solve(row["id"], s, session, float(row["settings"]["S_open"]), row["user_id"])
                    x = row["state"]
                    sess.q, sess.b, sess.spent, sess.last_t = int(x["q"]), float(x["b"]), float(x["spent"]), int(x["last_t"])
                    sess.history = row["history"]
                    if sess.history and sess.history[-1]["q_after"] != sess.q:
                        sess.history[-1].update(q_after=sess.q, corrected=True)
                    self.sessions[sess.id] = sess
                    n += 1
                except Exception as e:
                    failed += 1
                    log.warning("could not resume advisor session %s: %s", row["id"], e)
            if failed:
                self.resume_after = time.monotonic() + RESUME_RETRY_S
            else:
                self.resumed_for = session
            return n

    def set_holdings(self, sid: str, shares: int) -> AdvisorSession:
        """The user did not follow the last advice exactly: plan from the shares they really hold.

        The buy budget is left alone. It counts the buys the app has suggested, so the hard limit on their
        total holds whatever the user reports.
        """
        sess = self.sessions[sid]
        with sess.lock:
            if sess.closed or self.market.session() != sess.session or self.market.minute() >= self.market.session_minutes():
                raise ValueError("this advisor session is over")
            top = int(sess.dp.q_grid[-1])
            if not 0 <= shares <= top:
                raise ValueError(f"this session's plan covers 0 to {top:,} shares; for more, start a new session with "
                                 "your current holding")
            sess.q = int(shares)
            if sess.history:
                sess.history[-1].update(q_after=sess.q, corrected=True)
            if sess.spec.mode == "flat" and sess.last_t == sess.day.n - 1:
                sess.last_t -= 1  # the final trade depends on the holding: work it out again
            self._save(sess)
        return sess

    def decision_index(self, sess: AdvisorSession) -> int:
        return int(math.floor(self.market.minute() / sess.dt))

    def recommend(self, sid: str, force: bool = False) -> dict[str, Any]:
        """Advice for the current decision interval (computed once per interval unless ``force``)."""
        sess = self.sessions[sid]
        with sess.lock:
            if sess.ended:  # over is over, even if a rewound replay clock passes this point again
                return sess.ended
            if self.market.session() != sess.session:
                return self._expired(sess)
            t = self.decision_index(sess)
            if t < sess.last_t:
                return self._expired(sess, "the replay was rewound; start a new session from here")
            if self.market.minute() >= self.market.session_minutes():
                return self._close(sess)
            t = min(t, sess.day.n - 1)
            fresh = self.market.freshness(sess.settings.ticker)
            if fresh["stale"]:
                return self._paused(sess, t, fresh["reason"])
            if t <= sess.last_t and sess.history and not force:
                return sess.history[-1]
            S, src = self.market.last_price(sess.settings.ticker)
            bars = self.market.bars(sess.settings.ticker)
            st = State(t, np.array([S]), np.array([sess.q], dtype=np.int64), np.array([sess.b]), sess.S_open,
                       np.array([sess.spent]), np.array([five_minute_rv(bars)]))
            day, spec = sess.day, sess.spec
            t0 = time.perf_counter()
            if spec.mode == "flat" and t == day.n - 1:
                return self._final_trade(sess, t, S, src)
            adv = advise(spec, day, st, sess.dp.policy, n_paths=self.n_paths, n_rep=self.n_rep,
                         level=float(ADV["ci_level"]), min_gain=float(ADV["min_gain_usd"]), seed=t)
            V = float(day.volume[t])
            u = int(adv.u)
            # hard constraints again, outside the rollout: budget (costs included), cap, no shorting
            u_ok = int(project(spec, np.array([u]), np.array([sess.q], dtype=np.int64), np.array([sess.b]),
                               np.array([S]), V)[0])
            if u_ok != u or u not in adv.actions:
                u, reason = 0, "advice projected to HOLD by the budget or position limits"
            else:
                reason = adv.reason
            cost = float(spec.costs.cost(np.array([u]), np.array([S]), V)[0])
            spend = float(spec.costs.spend(np.array([u]), np.array([S]), V)[0])
            i = int(np.flatnonzero(adv.actions == u)[0]) if u in adv.actions else 0
            next_at = (t + 1) * sess.dt if t + 1 < day.n else self.market.session_minutes()
            minutes_to_next = max(next_at - self.market.minute(), 0.0)
            rec = {
                "session_id": sid, "mode": sess.mode, "session": str(sess.session.date()), "ticker": sess.settings.ticker,
                "minute": int(self.market.minute()), "t": t, "price": S, "price_source": src,
                "action": u, "label": "BUY" if u > 0 else "SELL" if u < 0 else "HOLD", "shares": abs(u),
                "gain": float(adv.gain[i]), "gain_lo": float(adv.lo[i]), "gain_hi": float(adv.hi[i]),
                **({} if adv.day_gain is None else {"day_gain": float(adv.day_gain[i]), "day_gain_lo": float(adv.day_lo[i]),
                                                    "day_gain_hi": float(adv.day_hi[i])}),
                "ci_level": float(ADV["ci_level"]), "numerical_se": float(adv.numerical_se[i]),
                "cost": cost, "spend": spend, "q": sess.q, "budget_left": sess.b, "budget_max": spec.B_max,
                "budget_used": spec.B_max - sess.b, "reason": reason,
                "next_update_in_min": round(minutes_to_next, 2),
                "candidates": adv.table(), "inputs": {
                    "half_spread_bp": spec.costs.half_spread * 1e4, "impact_eta": spec.costs.eta,
                    "risk": sess.settings.risk, "lam": spec.lam, "cap": spec.cap, "lot": spec.lot, "interval_min": sess.dt,
                    "eod_mode": spec.mode, "var_oc_har": float(day.var.sum()), "drift": "zero (no validated signal)",
                    "data": "IEX real time" if sess.mode == "live" else "stored SIP 1-minute bars"},
                "compute_seconds": round(time.perf_counter() - t0, 3),
                "disclaimer": DISCLAIMER,
            }
            return self._follow(sess, rec, t, S)

    def _follow(self, sess: AdvisorSession, rec: dict[str, Any], t: int, S: float) -> dict[str, Any]:
        """Log the advice, then assume it is followed (paper trading)."""
        u, spend = rec["action"], rec["spend"]
        # hard constraints, checked again outside the environment's projection
        if u > 0 and spend > sess.b + 1e-9:
            raise RuntimeError("internal error: advice exceeds the remaining budget")
        if u < 0 and not sess.spec.allow_short and sess.q + u < 0:
            raise RuntimeError("internal error: advice sells more shares than held")
        self.db.add_recommendation({k: rec[k] for k in (
            "session_id", "mode", "session", "ticker", "minute", "t", "price", "q", "budget_left", "action",
            "gain", "gain_lo", "gain_hi", "cost", "reason")} | {
            "created": pd.Timestamp.now().isoformat(),
            "state": {"t": t, "S": S, "q": sess.q, "b": sess.b, "spent": sess.spent},
            "rec": json.dumps(rec | {"q_after": sess.q + u, "budget_left_after": sess.b - spend})})
        sess.q += u
        sess.b -= spend
        sess.spent += spend
        sess.last_t = t
        rec.update({"q_after": sess.q, "budget_left_after": sess.b})
        sess.history.append(rec)
        self._save(sess)
        return rec

    def _final_trade(self, sess: AdvisorSession, t: int, S: float, src: str) -> dict[str, Any]:
        """Flat mode, last interval: whatever is still needed to end the day at the target, with no gain test."""
        spec, V = sess.spec, float(sess.day.volume[t])
        want = spec.target - sess.q
        u = int(project(replace(spec, cap=10**12), np.array([want]), np.array([sess.q], dtype=np.int64),
                        np.array([sess.b]), np.array([S]), V)[0])
        reason = (f"the day ends soon: this trade brings you to your end-of-day target of {spec.target:,} shares" if u == want and u
                  else f"you are at your end-of-day target of {spec.target:,} shares" if not want
                  else f"your end-of-day target is {spec.target:,} shares, but the budget left buys only {u:,} of the {want:,} needed")
        rec = {"session_id": sess.id, "mode": sess.mode, "session": str(sess.session.date()), "ticker": sess.settings.ticker,
               "minute": int(self.market.minute()), "t": t, "price": S, "price_source": src,
               "action": u, "label": "BUY" if u > 0 else "SELL" if u < 0 else "HOLD", "shares": abs(u),
               "gain": None, "gain_lo": None, "gain_hi": None,
               "cost": float(spec.costs.cost(np.array([u]), np.array([S]), V)[0]),
               "spend": float(spec.costs.spend(np.array([u]), np.array([S]), V)[0]),
               "q": sess.q, "budget_left": sess.b, "budget_max": spec.B_max, "budget_used": spec.B_max - sess.b,
               "reason": reason, "next_update_in_min": round(max(self.market.session_minutes() - self.market.minute(), 0.0), 2),
               "disclaimer": DISCLAIMER}
        return self._follow(sess, rec, t, S)

    def _paused(self, sess: AdvisorSession, t: int, reason: str) -> dict[str, Any]:
        """Live prices are stale: no advice on old prices. Nothing is logged; advice resumes with the data."""
        S, src = self.market.last_price(sess.settings.ticker)
        return {"session_id": sess.id, "label": "PAUSED", "action": 0, "shares": 0, "price": S, "price_source": src,
                "q": sess.q, "budget_left": sess.b, "budget_max": sess.spec.B_max, "minute": int(self.market.minute()),
                "t": t, "reason": f"{reason} Advice is paused until prices are current."}

    def _expired(self, sess: AdvisorSession, reason: str | None = None) -> dict[str, Any]:
        """The market moved to another day: this session's policy and prices no longer match, so it stops advising."""
        sess.closed = True
        S = sess.history[-1]["price"] if sess.history else sess.S_open
        sess.ended = {
                "session_id": sess.id, "label": "CLOSED", "action": 0, "shares": 0, "price": S,
                "price_source": f"last advice on {sess.session.date()}", "q": sess.q, "budget_left": sess.b,
                "budget_max": sess.spec.B_max, "minute": nyse.session_minutes(sess.session),
                "reason": reason or f"this session was for {sess.session.date()}; start a new one for the current day"}
        return sess.ended

    def _close(self, sess: AdvisorSession) -> dict[str, Any]:
        S, src = self.market.last_price(sess.settings.ticker)
        if not sess.closed:
            self.db.set_outcome(sess.id, S)
            sess.closed = True
        sess.ended = {
                "session_id": sess.id, "label": "CLOSED", "action": 0, "shares": 0, "price": S,
                "price_source": src, "q": sess.q, "budget_left": sess.b, "budget_max": sess.spec.B_max,
                "reason": "the session is over", "minute": int(self.market.minute())}
        return sess.ended

    def summary(self, sid: str) -> dict[str, Any]:
        sess = self.sessions[sid]
        return {"session_id": sid, "settings": sess.settings.__dict__, "mode": sess.mode,
                "session": str(sess.session.date()), "closed": sess.closed, "q": sess.q, "budget_left": sess.b,
                "budget_max": sess.spec.B_max, "half_spread_bp": sess.spec.costs.half_spread * 1e4,
                "cap": sess.spec.cap, "lot": sess.spec.lot, "history": sess.history[-400:] + ([sess.ended] if sess.ended else [])}


# --------------------------------------------------------------------------- VR lab race

def lab_race(problem_name: str, methods: list[str], n_paths: int = 4096, n_rep: int = 20,
             seed: int = 0) -> Iterator[dict[str, Any]]:
    """Equal-path race: after each replication, running mean, standard error, time and gain per method."""
    from mclab.vr.core import run, split_seeds
    from mclab.vr.problems import standard_problems
    from mclab.vr.registry import METHODS, applicable

    probs = {p.name: p for p in standard_problems()}
    if problem_name not in probs:
        raise ValueError(f"problem must be one of {list(probs)}")
    prob = probs[problem_name]
    ok = applicable(problem_name)
    bad = [m for m in methods if m not in ok]
    if bad:
        raise ValueError(f"not applicable to {problem_name}: {bad}; choose from {ok}")
    methods = ["plain_mc"] + [m for m in methods if m != "plain_mc"]
    n_paths = int(min(max(n_paths, 256), 2**16))
    n_rep = int(min(max(n_rep, 2), 100))
    vals: dict[str, list[float]] = {m: [] for m in methods}
    secs: dict[str, float] = dict.fromkeys(methods, 0.0)
    exact = float(prob.exact) if hasattr(prob, "exact") else None
    # One small untimed run per method first, so JIT compilation and first-call setup are not charged to
    # whichever method happens to run first (that inflated every time-adjusted gain against plain MC).
    for m in methods:
        fn, opts, _ = METHODS[m]
        run(fn, prob, 256, seed + 10_000, **opts)
    for r, s in enumerate(split_seeds(seed, n_rep)):
        rows = []
        for m in methods:
            fn, opts, _ = METHODS[m]
            e = run(fn, prob, n_paths, s, **opts)
            vals[m].append(e.value)
            secs[m] += e.wall_time
        base_var = np.var(vals["plain_mc"], ddof=1) if r else np.nan
        for m in methods:
            v = np.asarray(vals[m])
            var = float(np.var(v, ddof=1)) if r else float("nan")
            gain = (base_var * secs["plain_mc"]) / (var * secs[m]) if r and var > 0 else float("nan")
            rows.append({"method": m, "mean": float(v.mean()), "stderr": math.sqrt(var / len(v)) if r else None,
                         "seconds": secs[m], "var_ratio": float(base_var / var) if r and var > 0 else None,
                         "gain": float(gain) if math.isfinite(gain) else None, "last": float(v[-1])})
        yield {"problem": problem_name, "exact": exact, "replication": r + 1, "n_rep": n_rep,
               "n_paths": n_paths, "methods": rows}
