# Progress

## Current state (2026-12-13)
- **Phase 0 done** (tag `phase-0`). Next: Phase 1 (MC engine and price models).

## Done
### Phase 0: setup and data
- GitHub access confirmed; private repo `Prnv04/mc-lab` created; commit and push after every step via `scripts/git_step.sh` (lint, fast tests, secret check).
- Alpaca keys in `.env`; `scripts/check_keys.py` confirms read-only market-data access (SIP history works on the free plan).
- Inventory of the shared data folder in `results/data_inventory.md`; 6 dev-universe datasets imported to `data/raw/existing/` (daily OHLCV, VIX family, DGS3MO, earnings dates, OptionMetrics IV summaries, TAQ 5-minute realized measures).
- `mclab.data.download` fills the gaps (daily top-up, 2 years of Alpaca 1-minute SIP bars, VIX/rates top-up, option-chain snapshot, upcoming earnings, S&P 100/500 snapshots in `data/universe/`). Re-running downloads nothing new; `--from-scratch` rebuilds without the owner's folder; without keys it falls back to yfinance intraday and flags `short_history` in the manifest.
- `mclab.data.clean`: 500 regular sessions per ticker (2024-12-13 to 2026-12-11), 194,100 one-minute rows each, no NaNs or duplicate timestamps (asserted).
- `results/data_card.md` and `results/figures/spy_intraday_seasonality.png`: SPY U-shape ratio 1.44.

## Decisions
- Python 3.12 in `.venv`; exact versions pinned in `requirements.txt`.
- Shared data folder `D:\Projects\Data` (`../Data`) is read-only for this repo; reused data is copied into `data/raw/existing/`. No credentials were found in it.
- Daily bars keep Yahoo `auto_adjust=True`; when a new dividend re-scales the adjusted history (NVDA on this run), the symbol is refetched in full.
- Earnings dates: the IBES/Compustat history is kept as the base, because yfinance only returns the last few years.
- Reconcile check: 4 sessions over 0.5% (2025-04-09 tariff-pause rally; 2026-06-26 Russell reconstitution; one MSFT day). These are closing-auction effects, kept as they are.
- PLAN.md estimated ~1.2M one-minute rows per ticker for 2 years; regular-session data is ~195k (the raw pull with extended hours is ~0.24M to 0.48M). The estimate was wrong, not the data.
- The drive is exFAT, so git needed a `safe.directory` entry for this folder (same as the Volatility project).

## Open questions
- `make` is not installed on this Windows machine. Every Makefile target is a plain command; GNU make can be installed (`winget install ezwinports.make`) if the owner wants `make ...` to work.

## Next step
- Phase 1: `mc/rng.py`, `mc/paths.py` (GBM, GARCH, Heston QE, jumps, intraday), `mc/analytic.py`, performance benchmark.

## Push log
