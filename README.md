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
| 8 | Live data hardening | done (tag `phase-8`) |
| 9 | Invite-only accounts and limits | done (tag `phase-9`) |
| 10 | Deployment setup, recalibration, backups | built and tested in CI (tag `phase-10`); not hosted yet |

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

- Home: today's 90% range for SPY as the headline, over the simulation it comes from, and how it works.
- Market: S&P 100 heatmap, VIX level and term structure, P(up) and 90% range per stock. Uses completed sessions only (the replayed day joins once it has closed).
- Stock: fan chart, P(up), range, VaR/ES, simulated paths, histogram, the last finished session's forecast against what happened, and option prices (Monte Carlo, Black-Scholes, market). Simulation error and model uncertainty are shown separately.
- VR Lab: a race of the variance-reduction methods at equal paths, streamed; the gain column also charges for compute time.
- Advisor: BUY/SELL/HOLD with the risk-adjusted gain of the plan over holding to the close and its 90% interval, budget gauge, simulated P&L to the close (follow the advice vs hold), and a picker for the day to replay. If you did not follow a suggestion, enter the shares you really hold and the next one starts from there. In live mode, running sessions survive a restart of the server. Very large positions are planned in lots of several shares; "flat by the close" ends with the trade that reaches the target.
- Accuracy: measured forecast and advisor results. Methodology: the method and its limits. Settings: advisor defaults, password, and (for administrators) invites.

Colours mean one thing each: white is what really happened, violet-blue is what the model simulates, green and red are direction, and gold is a warning, the replay clock or a market-implied figure (`web/src/lib/theme.ts`).

The app only advises; it never places orders.

On Windows, double-click `start.cmd` to start both programs and open the site (about a minute), or run `.\start.cmd live` for today's market.

By hand: run the API first (`python -m mclab.api`), then in `web/`: `npm install` and `npm run dev` (http://localhost:3000). The API address is port 8000 on the machine that served the page, unless `NEXT_PUBLIC_API` is set. Node.js 20+ is needed; on this machine a portable Node is unpacked in `web/.node/` (git-ignored), used by `make web` and `make web-build`.

## API (Phase 6)

```
python -m mclab.api                          # replay of the last stored session at 1x, http://127.0.0.1:8000/docs
MCLAB_REPLAY=2026-12-11 MCLAB_REPLAY_SPEED=10 python -m mclab.api
MCLAB_MODE=live MCLAB_DATA_DIR=data/live python -m mclab.api   # today's IEX prices (market-data keys in .env)
```

| Route | What it returns |
|---|---|
| `GET /status`, `GET /universe`, `GET /quote/{ticker}` | mode, replay clock, NYSE open/next open; symbols; last price and day change |
| `GET /forecast/{ticker}?horizon=eod\|1d\|1w\|1m&model=ensemble&n=8192` | price quantiles, fan chart to the horizon, terminal histogram, P(up), VaR/ES, `numerical_se` and `model_spread` separately |
| `POST /lab/run` | VR race at equal paths, one JSON line per replication (running mean, standard error, time, gain) |
| `POST /advisor/session`, `GET /advisor/{id}/recommendation`, `GET /advisor/{id}/log` | advisor session (holdings, max buy budget, interval, end-of-day mode, risk); BUY/SELL/HOLD with the risk-adjusted gain of the plan over holding to the close (`day_gain`) and of this trade over waiting (`gain`), neither an expected profit, each with its 90% CI; the logged record |
| `GET /market?index=sp100\|sp500`, `GET /vix`, `GET /options/{ticker}?expiry=&kind=call\|put` | index overview (live prices in live mode) and VIX view; model vs market option prices at the stored snapshot date |
| `GET /forecast/{ticker}/yesterday`, `GET /advisor/{id}/outlook`, `GET /settings/status` | previous session's forecast vs the real path; simulated P&L to the close, follow vs hold; data mode and whether keys are set (never the keys) |
| `GET /accuracy` | E4 forecast accuracy, E7 backtest, the paper-trading record, data freshness |
| `GET /universe/{ticker}`, `POST /universe/{ticker}/prepare` | whether a ticker is ready; add any S&P 500 stock on demand |
| `/auth/*`, `/me/prefs`, `/holdings`, `/advisor/sessions`, `/admin/*` | login, per-user settings, saved holdings and sessions, invites and users |
| `GET /health`, `GET /health/deep` | is it up; does anything need attention (503 names the failing part) |
| `POST /replay` | change the replayed session, speed (1x to 60x), minute, pause/resume |
| `WS /stream` | send `{"subscribe": ["SPY"], "sessions": ["<id>"]}`; receive tick, forecast, recommendation and replay messages |

The advisor only advises: no broker trading or order endpoint is ever called (a test checks the source). The max buy budget is enforced by the environment's projection, again by the API before any advice is returned, and is tested with a faulty rollout that asks for unlimited buys. Every recommendation is stored in SQLite (`data/cache/api.sqlite`) with its state, and the close price and realized gain over holding are filled in when the session ends.

## Live mode (Phase 8)

Prices come from the Alpaca IEX market-data stream, with 1-minute bars fetched to fill gaps after a disconnect. If prices stop for too long, the site shows a banner, forecasts stop updating and the advisor says PAUSED instead of advising on old prices. Half days and closed days follow the NYSE calendar. The stored history is refreshed every weekday at 18:30 New York time, and whenever sessions are missing (after a restart, or if the computer was asleep); models are refitted from it for the next session. `MCLAB_DATA_DIR` keeps the live app's data apart from the experiments' data.

## Accounts (Phase 9)

Accounts are off on your own computer, where the API only listens on localhost. With `MCLAB_AUTH=on`, every route except the health checks and the login needs an account, and an account needs a single-use invite code:

```
python -m mclab.api.auth invite --admin    # the first administrator; later invites can be made in Settings
python -m mclab.api.auth users | disable NAME | enable NAME | reset NAME
```

Passwords are stored as salted scrypt hashes. Login tokens and invite codes are stored as SHA-256 hashes. Requests from other websites are refused, and logins, simulations and advisor sessions are rate limited. The API refuses to listen beyond localhost while accounts are off.

## Deployment (Phase 10)

`docker-compose.yml` runs the website, the API with its background jobs, and Caddy for HTTPS on one small server. `DEPLOY.md` has the steps, plus backups, alerts and updates. GitHub Actions runs the linter, the tests that need no market data, the website build, and a test of the whole hosted setup (`deploy/smoke_test.sh`) on every push.
