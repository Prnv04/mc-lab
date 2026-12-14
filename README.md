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
| 6 | Backend API | not started |
| 7a | Minimal UI | not started |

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
