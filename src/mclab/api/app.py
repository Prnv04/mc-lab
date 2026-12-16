"""FastAPI app (PLAN.md Phase 6). Run: ``uvicorn mclab.api.app:app`` or ``python -m mclab.api``.

Mode: replay of a stored session (``MCLAB_REPLAY=YYYY-MM-DD``, default: the last stored
session) or live (``MCLAB_MODE=live``; needs Alpaca market-data keys, IEX feed). The app
only advises: it never calls a broker trading or order endpoint.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from mclab.api import daymodel, insights
from mclab.api import services as sv
from mclab.api.db import DB
from mclab.api.hub import Client, Hub
from mclab.api.market import Market, ReplayClock
from mclab.config import path, universe

FORECAST_TTL_S = 300.0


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
    shares: int = Field(ge=0)
    budget_usd: float = Field(ge=0, description="Max buy budget (USD): a hard cap on suggested buys, costs included")
    interval_min: int = Field(5, ge=1, le=5)
    eod_mode: Literal["hold", "flat"] = "hold"
    flat_target: Literal["zero", "initial"] = "zero"
    risk: Literal["low", "medium", "high"] = "medium"
    allow_short: bool = False
    max_shares_per_trade: int | None = Field(None, ge=1)


@dataclass
class AppState:
    market: Market
    db: DB
    hub: Hub
    advisor: sv.Advisor
    cache: dict[tuple, tuple[float, dict]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def forecast_cached(self, ticker: str, horizon: str, model: str, n: int) -> dict[str, Any]:
        """Forecasts are cached for 5 minutes (wall clock live, session minutes in replay)."""
        m = self.market
        bucket = int(m.minute()) // 5 if m.mode == "replay" else int(time.time() // FORECAST_TTL_S)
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
            w = Workers(app.state.s)
            w.start()
        yield
        if w is not None:
            w.stop()

    app = FastAPI(title="MonteCarlo Lab API", version="0.6.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:3100", "http://127.0.0.1:3100"],
                       allow_methods=["*"], allow_headers=["*"])

    def S() -> AppState:
        return app.state.s

    def known(ticker: str) -> str:
        t = ticker.upper()
        f = path("data_processed") / "bars_1min" / f"symbol={t}.parquet"
        if not f.exists():
            raise HTTPException(404, f"no stored data for {t}")
        return t

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "mode": S().market.mode}

    @app.get("/status")
    def status() -> dict[str, Any]:
        from mclab.workers.scheduler import nyse_status
        m = S().market
        out = {"mode": m.mode, "session": str(m.session().date()), "minute": m.minute(),
               "data_delay": "replay of stored SIP 1-minute bars" if m.mode == "replay" else "IEX real time"}
        if m.replay is not None:
            out["replay"] = {"speed": m.replay.speed, "paused": m.replay.paused_at is not None,
                             "label": f"REPLAY: {m.replay.session.strftime('%b %d, %Y')}"}
        try:
            out["nyse"] = nyse_status()
        except Exception as e:  # calendar problems must not break the status route
            out["nyse"] = {"error": str(e)}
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

    @app.get("/quote/{ticker}")
    def quote(ticker: str) -> dict[str, Any]:
        t = known(ticker)
        m = S().market
        price, src = m.last_price(t)
        di = daymodel.day_inputs(t, m.session())
        o = m.open_price(t)
        return {"ticker": t, "price": price, "source": src, "mode": m.mode, "session": str(m.session().date()),
                "minute": m.minute(), "open": o, "prev_close": di.prev_close,
                "change": price - di.prev_close, "change_pct": price / di.prev_close - 1.0,
                "half_spread_bp_est": di.half_spread * 1e4}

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
    def replay_control(c: ReplayControl) -> dict[str, Any]:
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
        except FileNotFoundError as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/forecast/{ticker}/yesterday")
    async def get_yesterday(ticker: str) -> dict[str, Any]:
        return await view(insights.yesterday, known(ticker), S().market.session())

    @app.get("/options/{ticker}")
    async def get_options(ticker: str, expiry: str | None = None,
                          kind: Literal["call", "put"] = "call") -> dict[str, Any]:
        return await view(insights.options_view, known(ticker), expiry, kind)

    @app.get("/market")
    async def get_market() -> dict[str, Any]:
        return await view(insights.market_overview, S().market.session())

    @app.get("/vix")
    async def get_vix() -> dict[str, Any]:
        return await view(insights.vix_view, S().market.session())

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
    async def advisor_session(body: SessionIn) -> dict[str, Any]:
        t = known(body.ticker)
        settings = sv.AdvisorSettings(**(body.model_dump() | {"ticker": t}))
        try:
            sess = await run_in_threadpool(S().advisor.create, settings)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return S().advisor.summary(sess.id)

    def session_or_404(sid: str) -> str:
        if sid not in S().advisor.sessions:
            raise HTTPException(404, "unknown advisor session (sessions live in memory; create a new one)")
        return sid

    @app.get("/advisor/{sid}")
    def advisor_summary(sid: str) -> dict[str, Any]:
        return S().advisor.summary(session_or_404(sid))

    @app.get("/advisor/{sid}/recommendation")
    async def recommendation(sid: str) -> dict[str, Any]:
        return await run_in_threadpool(S().advisor.recommend, session_or_404(sid))

    @app.get("/advisor/{sid}/outlook")
    async def advisor_outlook(sid: str) -> dict[str, Any]:
        return await view(insights.pnl_outlook, S().advisor.sessions[session_or_404(sid)], S().market)

    @app.get("/advisor/{sid}/log")
    def advisor_log(sid: str) -> list[dict]:
        return S().db.recommendations(session_or_404(sid))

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
        out["data_freshness"] = {t: str(daymodel.sessions(t)[-1].date()) for t in universe("dev")}
        return json.loads(json.dumps(out, default=lambda v: None if v != v else float(v)))

    @app.websocket("/stream")
    async def stream(ws: WebSocket) -> None:
        """Send ``{"subscribe": ["SPY"], "sessions": ["<id>"]}``; receive tick, forecast, recommendation, replay."""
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
                c.tickers = {t.upper() for t in msg.get("subscribe", c.tickers)}
                c.sessions = set(msg.get("sessions", c.sessions))
                await ws.send_text(json.dumps({"type": "subscribed", "tickers": sorted(c.tickers),
                                               "sessions": sorted(c.sessions)}))
        except (WebSocketDisconnect, json.JSONDecodeError):
            pass
        finally:
            task.cancel()
            hub.clients.discard(c)

    return app


app = create_app()
