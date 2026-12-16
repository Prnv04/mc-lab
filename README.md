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
| 7b | Full UI (eight pages) | done (tag `phase-7b`) |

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

## Web UI (Phases 7a and 7b)

Next.js (App Router, TypeScript, Tailwind v4) in `web/`, talking to the API above. Pages:

- Home: path-rain hero and how it works.
- Market: S&P 100 heatmap, VIX level and term structure, P(up) and 90% range per stock. Uses completed sessions only.
- Stock: fan chart, P(up), range, VaR/ES, simulated paths, histogram, the previous session's forecast against what happened, and option prices (Monte Carlo, Black-Scholes, market). Simulation error and model uncertainty are shown separately.
- VR Lab: equal-cost race of the variance-reduction methods, streamed.
- Advisor: BUY/SELL/HOLD with the risk-adjusted gain over holding and its 90% interval, budget gauge, simulated P&L to the close (follow the advice vs hold), and a picker for the day to replay.
- Accuracy: measured forecast and advisor results. Methodology: the method and its limits. Settings: advisor defaults, kept in the browser.

 The app only advises; it never places orders.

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
| `POST /advisor/session`, `GET /advisor/{id}/recommendation`, `GET /advisor/{id}/log` | advisor session (holdings, max buy budget, interval, end-of-day mode, risk); BUY/SELL/HOLD with the risk-adjusted gain over holding (not expected profit) and its 90% CI; the logged record |
| `GET /market`, `GET /vix`, `GET /options/{ticker}?expiry=&kind=call\|put` | S&P 100 overview and VIX view from completed sessions; model vs market option prices at the stored snapshot date |
| `GET /forecast/{ticker}/yesterday`, `GET /advisor/{id}/outlook`, `GET /settings/status` | previous session's forecast vs the real path; simulated P&L to the close, follow vs hold; data mode and whether keys are set (never the keys) |
| `GET /accuracy` | E4 forecast accuracy, E7 backtest, the paper-trading record, data freshness |
| `POST /replay` | change the replayed session, speed (1x to 60x), minute, pause/resume |
| `WS /stream` | send `{"subscribe": ["SPY"], "sessions": ["<id>"]}`; receive tick, forecast, recommendation and replay messages |

The advisor only advises: no broker trading or order endpoint is ever called (a test checks the source). The max buy budget is enforced by the environment's projection, again by the API before any advice is returned, and is tested with a faulty rollout that asks for unlimited buys. Every recommendation is stored in SQLite (`data/cache/api.sqlite`) with its state, and the close price and realized gain over holding are filled in when the session ends.
