# MonteCarlo Lab

MonteCarlo Lab simulates thousands of possible price paths for a stock from now until the market close (or a longer horizon). It uses volatility models calibrated to market data, the VIX and option prices, and applies a library of variance-reduction techniques so the estimates are precise at low compute cost. On top of the simulator, a reinforcement-learning advisor takes the user's current holdings, a maximum buy budget in USD and the live price, and every 1 to 5 minutes recommends how many shares to buy, sell or hold to maximize risk-adjusted expected profit by the end of the session.

Educational tool, not financial advice. The app only advises; it never places orders.

Final project for ELEN E6885 (Reinforcement Learning), Columbia, Fall 2026.

## Status

| Phase | Description | Status |
|---|---|---|
| 0 | Setup and data | done (tag `phase-0`) |
| 1 | MC engine and price models | done (tag `phase-1`) |
| 2 | Variance-reduction library | done (tag `phase-2`) |
| 3 | Calibration and forecast accuracy | done (tag `phase-3`) |
| 4 | RL inventory advisor | done (tag `phase-4`) |
| 5 | Experiments | done (tag `phase-5`) |
| 6 | Backend API | done (tag `phase-6`) |
| 7a | Minimal UI | done (tag `phase-7a`) |

## Setup

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
cp .env.example .env    # add Alpaca paper-account keys (market data only)
make check-keys
make data
make test
```

The plan is in `PLAN.md`; progress notes are in `PROGRESS.md`.

## Web UI (Phase 7a)

Next.js (App Router, TypeScript, Tailwind v4) in `web/`, talking to the API above. Pages: Home (path-rain hero), Stock (fan chart, P(up), range, VaR/ES, simulated paths, histogram; simulation error and model uncertainty shown separately), VR Lab (equal-cost race of the variance-reduction methods, streamed), Advisor (BUY/SELL/HOLD with the gain over holding and its 90% interval, budget gauge, suggestions on the price chart). The app only advises; it never places orders.

Run the API first (`python -m mclab.api`), then in `web/`: `npm install` and `npm run dev` (http://localhost:3000). The API URL comes from `NEXT_PUBLIC_API` (see `web/.env.example`). Node.js 20+ is needed; on this machine a portable Node is unpacked in `web/.node/` (git-ignored), used by `make web` and `make web-build`.

## API (Phase 6)

```
python -m mclab.api                          # replay of the last stored session at 1x, http://127.0.0.1:8000/docs
MCLAB_REPLAY=2026-12-11 MCLAB_REPLAY_SPEED=10 python -m mclab.api
MCLAB_MODE=live python -m mclab.api          # today's IEX bars from the Alpaca market-data API (keys in .env)
```

| Route | What it returns |
|---|---|
| `GET /status`, `GET /universe`, `GET /quote/{ticker}` | mode, replay clock, NYSE open/next open; symbols; last price and day change |
| `GET /forecast/{ticker}?horizon=eod\|1d\|1w\|1m&model=ensemble&n=8192` | price quantiles, fan chart to the horizon, terminal histogram, P(up), VaR/ES, `numerical_se` and `model_spread` separately |
| `POST /lab/run` | VR race at equal paths, one JSON line per replication (running mean, standard error, time, gain) |
| `POST /advisor/session`, `GET /advisor/{id}/recommendation`, `GET /advisor/{id}/log` | advisor session (holdings, max buy budget, interval, end-of-day mode, risk); BUY/SELL/HOLD with the expected change in end-of-day P&L and its 90% CI; the logged record |
| `GET /accuracy` | E4 forecast accuracy, E7 backtest, the paper-trading record, data freshness |
| `POST /replay` | change the replayed session, speed (1x to 60x), minute, pause/resume |
| `WS /stream` | send `{"subscribe": ["SPY"], "sessions": ["<id>"]}`; receive tick, forecast, recommendation and replay messages |

The advisor only advises: no broker trading or order endpoint is ever called (a test checks the source). The max buy budget is enforced by the environment's projection, again by the API before any advice is returned, and is tested with a faulty rollout that asks for unlimited buys. Every recommendation is stored in SQLite (`data/cache/api.sqlite`) with its state, and the close price and realized gain over holding are filled in when the session ends.
