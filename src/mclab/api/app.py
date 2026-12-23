"""FastAPI app (PLAN.md Phase 6). Run: ``uvicorn mclab.api.app:app`` or ``python -m mclab.api``.

Mode: replay of a stored session (``MCLAB_REPLAY=YYYY-MM-DD``, default: the last stored
session) or live (``MCLAB_MODE=live``; needs Alpaca market-data keys, IEX feed). The app
only advises: it never calls a broker trading or order endpoint.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from mclab.api import auth, daymodel, insights, nyse
from mclab.api import services as sv
from mclab.api.db import DB
from mclab.api.hub import Client, Hub
from mclab.api.market import Market, ReplayClock
from mclab.config import path, universe
from mclab.workers.alerts import alert
from mclab.workers.refresh import Refresher

FORECAST_TTL_S = 300.0
LOCAL_ORIGIN = r"http://(localhost|127\.0\.0\.1):\d+"  # used when MCLAB_ORIGINS is not set
TICKER = re.compile(r"[A-Z]{1,5}(-[A-Z])?")


class ReplayControl(BaseModel):
    session: str | None = None
    speed: float | None = Field(None, ge=1, le=60)
    minute: float | None = Field(None, ge=0, le=390)
    action: Literal["pause", "resume"] | None = None


class LabRun(BaseModel):
    problem: str = "asian_arith"
    methods: list[str] = ["antithetic", "control_variate", "rqmc_pca"]
    n_paths: int = Field(4096, ge=256, le=65536)
    n_rep: int = Field(20, ge=2, le=100)
    seed: int = 0


class SessionIn(BaseModel):
    ticker: str
    shares: int = Field(ge=0, le=10_000_000)
    budget_usd: float = Field(ge=0, le=1e9, description="Max buy budget (USD): a hard cap on suggested buys, costs included")
    interval_min: int = Field(5, ge=1, le=5)
    eod_mode: Literal["hold", "flat"] = "hold"
    flat_target: Literal["zero", "initial"] = "zero"
    risk: Literal["low", "medium", "high"] = "medium"
    allow_short: bool = False
    max_shares_per_trade: int | None = Field(None, ge=1)


class HoldingsNow(BaseModel):
    shares: int = Field(ge=0, le=10_000_000)


class Login(BaseModel):
    name: str = Field(max_length=64)
    password: str = Field(max_length=auth.MAX_PASSWORD)


class Signup(Login):
    code: str = Field(max_length=64)


class NewPassword(BaseModel):
    current: str = Field(max_length=auth.MAX_PASSWORD)
    new: str = Field(max_length=auth.MAX_PASSWORD)


class Prefs(BaseModel):
    budget_usd: float = Field(10000, ge=0, le=1e9)
    interval_min: int = Field(5, ge=1, le=5)
    risk: Literal["low", "medium", "high"] = "medium"


class Holding(BaseModel):
    """A saved holding: what the advisor form is filled with, not a brokerage position."""

    shares: int = Field(ge=0, le=10_000_000)
    budget_usd: float = Field(ge=0, le=1e9)
    interval_min: int = Field(5, ge=1, le=5)
    eod_mode: Literal["hold", "flat"] = "hold"
    flat_target: Literal["zero", "initial"] = "zero"
    risk: Literal["low", "medium", "high"] = "medium"


log = logging.getLogger(__name__)


@dataclass
class AppState:
    market: Market
    db: DB
    hub: Hub
    advisor: sv.Advisor
    cache: dict[tuple, tuple[float, dict]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    market_viewed: dict[str, float] = field(default_factory=dict)  # index -> last time the Market page asked

    def __post_init__(self) -> None:
        self.refresh = Refresher(self.reload_data, alert)
        self.accounts = auth.Accounts(self.db)
        self.limits = auth.RateLimit()

    def reload_data(self) -> None:
        """New files are in place: forget everything derived from the old ones."""
        daymodel.clear_caches()
        insights.clear_caches()
        with self.lock:
            self.cache.clear()

    def forecast_cached(self, ticker: str, horizon: str, model: str, n: int) -> dict[str, Any]:
        """Forecasts are cached for 5 session minutes."""
        m = self.market
        bucket = int(m.minute()) // 5 if m.mode == "replay" or m.is_open() else int(time.time() // FORECAST_TTL_S)
        key = (m.mode, str(m.session().date()), ticker, horizon, model, n, bucket)
        with self.lock:
            hit = self.cache.get(key)
        if hit is not None:
            return hit[1]
        fc = sv.forecast(m, ticker, horizon, model, n)
        with self.lock:
            if len(self.cache) > 500:
                self.cache.clear()
            self.cache[key] = (time.time(), fc)
        return fc


def default_replay_date(tickers: list[str]) -> pd.Timestamp:
    return min(daymodel.sessions(t)[-1] for t in tickers)


def make_state(mode: str | None = None, replay_date: str | None = None, db_file: str | None = None,
               speed: float = 1.0) -> AppState:
    from dotenv import load_dotenv

    load_dotenv(path("results").parent / ".env")  # Alpaca market-data keys for live mode (never logged)
    mode = mode or os.environ.get("MCLAB_MODE", "replay")
    replay = None
    if mode == "replay":
        d = replay_date or os.environ.get("MCLAB_REPLAY")
        session = pd.Timestamp(d) if d else default_replay_date(universe("dev"))
        replay = ReplayClock(session, speed=float(os.environ.get("MCLAB_REPLAY_SPEED", speed)))
    market = Market(replay)
    db = DB(db_file or os.environ.get("MCLAB_DB", str(path("data_cache") / "api.sqlite")))
    return AppState(market, db, Hub(), sv.Advisor(market, db))


def create_app(state: AppState | None = None, workers: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.s = state or make_state()
        app.state.s.hub.loop = asyncio.get_running_loop()
        w = None
        if workers:
            from mclab.workers.scheduler import Workers
            w = app.state.workers = Workers(app.state.s)
            w.start()
        yield
        if w is not None:
            w.stop()

    need_login = auth.enabled()
    docs = {} if not need_login else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="MonteCarlo Lab API", version="1.0.0", lifespan=lifespan, **docs)
    origins = [o.strip().rstrip("/") for o in os.environ.get("MCLAB_ORIGINS", "").split(",") if o.strip()]

    def own_origin(origin: str | None) -> bool:
        """Browsers send Origin with posts and websockets: other sites must not act with a visitor's login."""
        if origin is None:
            return True
        return origin in origins if origins else re.fullmatch(LOCAL_ORIGIN, origin) is not None

    OPEN = {"/", "/health", "/health/deep", "/auth/status", "/auth/login", "/auth/signup"}

    @app.middleware("http")
    async def guard(request: Request, call_next: Any) -> Response:
        url, method = request.url.path, request.method
        if method not in ("GET", "HEAD", "OPTIONS") and not own_origin(request.headers.get("origin")):
            return JSONResponse({"detail": "request from another site refused"}, status_code=403)
        s: AppState = app.state.s
        user = s.accounts.user_for(request.cookies.get(auth.COOKIE)) if need_login else auth.LOCAL
        request.state.user = user
        if need_login:
            who = f"u{user.id}" if user else f"ip{request.client.host if request.client else '?'}"
            special = auth.limit_for(method, url)
            wait = s.limits.hit("all", who, *auth.ALL_LIMIT) or (s.limits.hit(special[0], who, *special[1:]) if special else 0.0)
            if wait:
                return JSONResponse({"detail": f"too many requests; try again in {int(wait) + 1} s"}, status_code=429,
                                    headers={"Retry-After": str(int(wait) + 1)})
            if user is None and url not in OPEN and method != "OPTIONS":
                return JSONResponse({"detail": "please sign in"}, status_code=401)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(FileNotFoundError)
    async def no_data_yet(request: Request, e: FileNotFoundError) -> JSONResponse:
        """A new server has no history until its first refresh ends."""
        log.warning("%s: %s", request.url.path, e)
        busy = app.state.s.refresh.running is not None
        return JSONResponse({"detail": "the market history is still being downloaded; try again in a few minutes"
                             if busy else "this data is not available on the server"}, status_code=503)

    # added last, so it is outermost: refusals above also carry the CORS headers
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_origin_regex=None if origins else LOCAL_ORIGIN,
                       allow_credentials=True, allow_methods=["GET", "POST", "PUT", "DELETE"], allow_headers=["Content-Type"])

    def S() -> AppState:
        return app.state.s

    @lru_cache(maxsize=1)
    def supported() -> set[str]:
        """Tickers that can be added: the development set, the S&P 100 and the S&P 500."""
        out = set(universe("dev"))
        for name in ("sp100", "sp500"):
            try:
                out |= set(universe(name))
            except KeyError:
                pass
        return out

    def has_data(t: str) -> bool:
        return bool(TICKER.fullmatch(t)) and (path("data_processed") / "bars_1min" / f"symbol={t}.parquet").exists()

    def known(ticker: str) -> str:
        t = ticker.upper()
        if not TICKER.fullmatch(t):
            raise HTTPException(404, "not a ticker")
        if not has_data(t):
            if S().refresh.running and t in universe("dev"):
                raise HTTPException(503, f"the history of {t} is still being downloaded; try again in a few minutes")
            raise HTTPException(404, f"{t} has not been added yet" if t in supported() else
                                f"{t} is not available: the app covers the S&P 500")
        return t

    @app.get("/", include_in_schema=False)
    def root() -> HTMLResponse:
        return HTMLResponse("<title>MonteCarlo Lab API</title><p>This is the MonteCarlo Lab data server, and it is running. "
                            "The website is a separate program: on this computer it is at "
                            "<a href='http://localhost:3000'>http://localhost:3000</a> once started (start.cmd starts both).</p>")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "mode": S().market.mode}

    @app.get("/health/deep")
    def health_deep() -> JSONResponse:
        """For monitoring: 503 with the failing part named when the app needs attention."""
        s, bad = S(), []
        try:
            s.db.ping()
        except Exception:
            bad.append("database")
        if s.market.mode == "live":
            if s.market.freshness()["stale"]:
                bad.append("live feed")
            if s.refresh.behind_cached() > 1:
                bad.append("history behind")
        return JSONResponse({"ok": not bad, "failing": bad}, status_code=503 if bad else 200)

    # ------------------------------------------------------------ accounts
    def me(request: Request) -> auth.User:
        return request.state.user

    def admin_only(request: Request) -> auth.User:
        u = me(request)
        if not u.admin:
            raise HTTPException(403, "only an administrator can do this")
        return u

    def signed_in(request: Request, response: Response, user: auth.User) -> dict[str, Any]:
        response.set_cookie(auth.COOKIE, S().accounts.open_login(user), max_age=auth.SESSION_DAYS * 86400, httponly=True,
                            samesite="lax", secure=request.url.scheme == "https", path="/")
        return {"name": user.name, "admin": user.admin}

    def account(fn: Any, *args: Any) -> Any:
        try:
            return fn(*args)
        except auth.AuthError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/auth/status")
    def auth_status(request: Request) -> dict[str, Any]:
        u = request.state.user
        return {"required": need_login, "user": {"name": u.name, "admin": u.admin} if u else None}

    @app.post("/auth/login")
    def login(b: Login, request: Request, response: Response) -> dict[str, Any]:
        # also limited per username, so that many addresses cannot share the guessing
        wait = S().limits.hit("name", b.name.strip().lower(), 10, 300.0)
        if wait:
            raise HTTPException(429, f"too many attempts; try again in {int(wait) + 1} s")
        return signed_in(request, response, account(S().accounts.login, b.name, b.password))

    @app.post("/auth/signup")
    def signup(b: Signup, request: Request, response: Response) -> dict[str, Any]:
        return signed_in(request, response, account(S().accounts.signup, b.code, b.name, b.password))

    @app.post("/auth/logout")
    def logout(request: Request, response: Response) -> dict[str, Any]:
        S().accounts.close_login(request.cookies.get(auth.COOKIE))
        response.delete_cookie(auth.COOKIE, path="/")
        return {"ok": True}

    @app.post("/auth/password")
    def password(b: NewPassword, request: Request, response: Response) -> dict[str, Any]:
        u = me(request)
        if u.id == auth.LOCAL.id:
            raise HTTPException(409, "accounts are off on this server")
        account(S().accounts.login, u.name, b.current)
        account(S().accounts.set_password, u.id, b.new)
        return signed_in(request, response, u)  # every other device is signed out

    @app.post("/admin/invites")
    def invite(request: Request) -> dict[str, Any]:
        return {"code": S().accounts.invite(created_by=admin_only(request).id), "days": auth.INVITE_DAYS}

    @app.get("/admin/users")
    def users(request: Request) -> list[dict[str, Any]]:
        admin_only(request)
        return S().accounts.users()

    @app.post("/admin/users/{uid}/{action}")
    def user_access(uid: int, action: Literal["disable", "enable"], request: Request) -> dict[str, Any]:
        if uid == admin_only(request).id:
            raise HTTPException(400, "you cannot disable your own account")
        S().accounts.set_disabled(uid, action == "disable")
        return {"ok": True}

    # ------------------------------------------------------------ per-user settings
    @app.get("/me/prefs")
    def get_prefs(request: Request) -> dict[str, Any]:
        row = S().db.one("SELECT data FROM prefs WHERE user_id = ?", (me(request).id,))
        return json.loads(row["data"]) if row else Prefs().model_dump()

    @app.put("/me/prefs")
    def put_prefs(b: Prefs, request: Request) -> dict[str, Any]:
        S().db.run("INSERT OR REPLACE INTO prefs VALUES (?,?)", (me(request).id, b.model_dump_json()))
        return b.model_dump()

    @app.get("/holdings")
    def holdings(request: Request) -> list[dict[str, Any]]:
        rows = S().db.all("SELECT ticker, data FROM holdings WHERE user_id = ? ORDER BY ticker", (me(request).id,))
        return [{"ticker": x["ticker"], **json.loads(x["data"])} for x in rows]

    @app.put("/holdings/{ticker}")
    def put_holding(ticker: str, b: Holding, request: Request) -> dict[str, Any]:
        t, uid = known(ticker), me(request).id
        if len(holdings(request)) >= 100 and not S().db.one("SELECT 1 x FROM holdings WHERE user_id=? AND ticker=?", (uid, t)):
            raise HTTPException(422, "at most 100 saved holdings")
        S().db.run("INSERT OR REPLACE INTO holdings VALUES (?,?,?,?)", (uid, t, b.model_dump_json(), time.time()))
        return {"ticker": t, **b.model_dump()}

    @app.delete("/holdings/{ticker}")
    def delete_holding(ticker: str, request: Request) -> dict[str, Any]:
        return {"deleted": S().db.run("DELETE FROM holdings WHERE user_id = ? AND ticker = ?", (me(request).id, ticker.upper()))}

    @app.get("/status")
    def status() -> dict[str, Any]:
        m = S().market
        out: dict[str, Any] = {
            "mode": m.mode, "session": str(m.session().date()), "minute": m.minute(), "session_minutes": m.session_minutes(),
            "data_delay": "replay of stored SIP 1-minute bars" if m.mode == "replay" else "IEX real time",
            "nyse": nyse.status()}
        if m.replay is not None:
            out["replay"] = {"speed": m.replay.speed, "paused": m.replay.paused_at is not None,
                             "label": f"REPLAY: {m.replay.session.strftime('%b %d, %Y')}"}
        else:
            w = getattr(app.state, "workers", None)
            feed = w.feed.status() if w is not None and w.feed is not None else None
            out["feed"] = {**m.freshness(), "stream": bool(feed and feed["connected"])}
            out["history"] = {"behind": S().refresh.behind_cached(), "updating": S().refresh.running is not None}
        return out

    @app.get("/universe")
    def get_universe() -> dict[str, Any]:
        dev = universe("dev")
        ud = path("universe_dir")
        out: dict[str, Any] = {"dev": dev}
        for name in ("sp100", "sp500"):
            files = sorted(ud.glob(f"{name}_*.csv"))
            if files:
                df = pd.read_csv(files[-1])
                col = next((c for c in df.columns if c.lower() in ("symbol", "ticker")), df.columns[0])
                out[name] = {"asof": files[-1].stem.split("_")[-1], "symbols": df[col].astype(str).tolist()}
        stored = sorted(p.stem.split("=")[1] for p in (path("data_processed") / "bars_1min").glob("symbol=*.parquet"))
        out["with_intraday_data"] = stored
        return out

    @app.get("/universe/{ticker}")
    def ticker_state(ticker: str) -> dict[str, Any]:
        """Whether a ticker is ready, being prepared, can be added, or is not covered."""
        t = ticker.upper()
        if has_data(t):
            return {"ticker": t, "state": "ready"}
        if t not in supported():
            return {"ticker": t, "state": "unknown", "detail": f"{t[:12]} is not in the S&P 500 list this app covers."}
        p = S().refresh.preparing.get(t)
        if p == "preparing" or (S().refresh.running and t in universe("dev")):  # a new server is loading these
            return {"ticker": t, "state": "preparing"}
        return {"ticker": t, "state": "available", **({"detail": p} if p else {})}

    @app.post("/universe/{ticker}/prepare")
    def prepare(ticker: str) -> dict[str, Any]:
        st = ticker_state(ticker)
        if st["state"] == "available":
            S().refresh.prepare(st["ticker"])
            return {"ticker": st["ticker"], "state": "preparing"}
        return st

    @app.get("/quote/{ticker}")
    def quote(ticker: str) -> dict[str, Any]:
        t = known(ticker)
        m = S().market
        try:
            m.ensure(t)
        except ValueError as e:
            raise HTTPException(503, str(e)) from e
        price, src = m.last_price(t)
        di = daymodel.day_inputs(t, m.session())
        o = m.open_price(t)
        return {"ticker": t, "price": price, "source": src, "mode": m.mode, "session": str(m.session().date()),
                "minute": m.minute(), "open": o, "prev_close": di.prev_close,
                "change": price - di.prev_close, "change_pct": price / di.prev_close - 1.0,
                "half_spread_bp_est": di.half_spread * 1e4, "feed": m.freshness(t)}

    @app.get("/bars/{ticker}")
    def bars(ticker: str) -> dict[str, Any]:
        """The current session's 1-minute bars released so far (time = session minute; 0 is 09:30 New York)."""
        t = known(ticker)
        m = S().market
        b = m.bars(t)
        return {"ticker": t, "session": str(m.session().date()), "mode": m.mode, "minute": m.minute(),
                "bars": b[["minute", "open", "high", "low", "close", "volume"]].to_dict(orient="records")}

    @app.get("/replay/sessions/{ticker}")
    def replay_sessions(ticker: str) -> dict[str, Any]:
        t = known(ticker)
        s = daymodel.sessions(t)
        return {"ticker": t, "first": str(s[0].date()), "last": str(s[-1].date()),
                "recent": [str(d.date()) for d in s[-30:]]}


    @app.post("/replay")
    def replay_control(c: ReplayControl, request: Request) -> dict[str, Any]:
        admin_only(request)  # the replay clock is shared by everyone on the server
        m = S().market
        if m.replay is None:
            raise HTTPException(409, "the server runs in live mode")
        if c.session:
            d = pd.Timestamp(c.session)
            if d not in daymodel.sessions(universe("dev")[0]):
                raise HTTPException(404, f"no stored full session on {c.session}")
            m.replay.session = d
            m.replay.seek(0)
        if c.speed is not None:
            m.replay.set_speed(c.speed)
        if c.minute is not None:
            m.replay.seek(c.minute)
        if c.action == "pause":
            m.replay.pause()
        elif c.action == "resume":
            m.replay.resume()
        return status()

    @app.get("/forecast/{ticker}")
    async def get_forecast(ticker: str, horizon: Literal["eod", "1d", "1w", "1m"] = "eod",
                           model: str = "ensemble", n: int = Query(8192, ge=1024, le=65536)) -> dict[str, Any]:
        t = known(ticker)
        try:
            return await run_in_threadpool(S().forecast_cached, t, horizon, model, n)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e


    async def view(fn, *args: Any) -> dict[str, Any]:
        try:
            return await run_in_threadpool(fn, *args)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/forecast/{ticker}/yesterday")
    async def get_yesterday(ticker: str) -> dict[str, Any]:
        return await view(insights.yesterday, known(ticker), S().market.known_before())

    @app.get("/options/{ticker}")
    async def get_options(ticker: str, expiry: str | None = None,
                          kind: Literal["call", "put"] = "call") -> dict[str, Any]:
        return await view(insights.options_view, known(ticker), expiry, kind)

    @app.get("/market")
    async def get_market(index: Literal["sp100", "sp500"] = "sp100") -> dict[str, Any]:
        s = S()
        s.market_viewed[index] = time.monotonic()
        return await view(insights.market_overview, s.market.known_before(), index, s.market)

    @app.get("/vix")
    async def get_vix() -> dict[str, Any]:
        return await view(insights.vix_view, S().market.known_before())

    @app.get("/settings/status")
    def settings_status() -> dict[str, Any]:
        """Which keys are configured (yes or no only, never their values)."""
        return {"mode": S().market.mode, "keys": insights.key_status()}

    @app.get("/lab/options")
    def lab_options() -> dict[str, Any]:
        from mclab.vr.problems import standard_problems
        from mclab.vr.registry import applicable
        return {p.name: applicable(p.name) for p in standard_problems()}

    @app.post("/lab/run")
    async def lab_run(r: LabRun) -> StreamingResponse:
        """Streams one JSON line per replication (newline-delimited JSON)."""
        try:
            gen = sv.lab_race(r.problem, r.methods, r.n_paths, r.n_rep, r.seed)
            first = await run_in_threadpool(next, gen)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

        async def lines():
            yield json.dumps(first) + "\n"
            async for row in iterate_in_threadpool(gen):
                yield json.dumps(row) + "\n"
        return StreamingResponse(lines(), media_type="application/x-ndjson")


    @app.post("/advisor/session")
    async def advisor_session(body: SessionIn, request: Request) -> dict[str, Any]:
        t = known(body.ticker)
        settings = sv.AdvisorSettings(**(body.model_dump() | {"ticker": t}))
        try:
            sess = await run_in_threadpool(S().advisor.create, settings, me(request).id)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return S().advisor.summary(sess.id)

    def owned(sid: str, user: auth.User) -> bool:
        x = S().advisor.sessions.get(sid)
        return x is not None and x.user_id == user.id

    def session_or_404(sid: str, request: Request) -> str:
        if not owned(sid, me(request)):  # someone else's session looks the same as a missing one
            raise HTTPException(404, "unknown advisor session (it was stopped, or it was for another day); start a new one")
        return sid

    @app.get("/advisor/sessions")
    def advisor_sessions(request: Request) -> list[dict[str, Any]]:
        """The user's sessions for the day on screen, newest first (so a page reload or server restart keeps them)."""
        S().advisor.resume()
        adv, day = S().advisor, S().market.session()
        return [adv.summary(k) for k, x in reversed(list(adv.sessions.items()))
                if x.user_id == me(request).id and x.session == day]

    @app.delete("/advisor/{sid}")
    def advisor_stop(sid: str, request: Request) -> dict[str, Any]:
        S().advisor.stop(session_or_404(sid, request))
        return {"ok": True}

    @app.put("/advisor/{sid}/holdings")
    async def advisor_holdings(sid: str, b: HoldingsNow, request: Request) -> dict[str, Any]:
        """What the user really holds now, when they did not follow the last advice exactly."""
        await view(S().advisor.set_holdings, session_or_404(sid, request), b.shares)
        return S().advisor.summary(sid)

    @app.get("/advisor/{sid}")
    def advisor_summary(sid: str, request: Request) -> dict[str, Any]:
        return S().advisor.summary(session_or_404(sid, request))

    @app.get("/advisor/{sid}/recommendation")
    async def recommendation(sid: str, request: Request) -> dict[str, Any]:
        return await run_in_threadpool(S().advisor.recommend, session_or_404(sid, request))

    @app.get("/advisor/{sid}/outlook")
    async def advisor_outlook(sid: str, request: Request) -> dict[str, Any]:
        return await view(insights.pnl_outlook, S().advisor.sessions[session_or_404(sid, request)], S().market)

    @app.get("/advisor/{sid}/log")
    def advisor_log(sid: str, request: Request) -> list[dict]:
        return S().db.recommendations(session_or_404(sid, request))

    @app.get("/accuracy")
    def accuracy() -> dict[str, Any]:
        res = path("results")
        out: dict[str, Any] = {}
        e4 = res / "E4"
        if (e4 / "acceptance.json").exists():
            out["forecast_acceptance"] = json.loads((e4 / "acceptance.json").read_text())
            out["forecast_models"] = pd.read_csv(e4 / "summary_heldout.csv").to_dict(orient="records")
            out["forecast_config"] = json.loads((e4 / "config.json").read_text())
        e7 = res / "E7"
        if (e7 / "acceptance.json").exists():
            out["advisor_backtest"] = json.loads((e7 / "acceptance.json").read_text())
            out["advisor_backtest_config"] = json.loads((e7 / "config.json").read_text())
        out["paper_trading"] = S().db.record()
        out["data_freshness"] = {t: str(daymodel.sessions(t)[-1].date()) for t in universe("dev") if has_data(t)}
        return json.loads(json.dumps(out, default=lambda v: None if v != v else float(v)))

    @app.websocket("/stream")
    async def stream(ws: WebSocket) -> None:
        """Send ``{"subscribe": ["SPY"], "sessions": ["<id>"]}``; receive tick, forecast, recommendation, replay."""
        user = S().accounts.user_for(ws.cookies.get(auth.COOKIE)) if need_login else auth.LOCAL
        if user is None or not own_origin(ws.headers.get("origin")):
            await ws.close(code=4401 if user is None else 4403)
            return
        await ws.accept()
        c = Client(ws)
        hub = S().hub
        hub.clients.add(c)

        async def sender() -> None:
            while True:
                await ws.send_text(await c.queue.get())

        task = asyncio.create_task(sender())
        try:
            while True:
                msg = json.loads(await ws.receive_text())
                c.tickers = {t for t in (str(x).upper() for x in list(msg.get("subscribe", c.tickers))[:20]) if has_data(t)}
                c.sessions = {str(x) for x in msg.get("sessions", c.sessions) if owned(str(x), user)}
                await ws.send_text(json.dumps({"type": "subscribed", "tickers": sorted(c.tickers),
                                               "sessions": sorted(c.sessions)}))
        except (WebSocketDisconnect, json.JSONDecodeError, AttributeError, TypeError):
            pass
        finally:
            task.cancel()
            hub.clients.discard(c)

    return app


app = create_app()
