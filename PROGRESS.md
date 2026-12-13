# Progress

## Current state (2026-12-13)
- **Phase 1 done** (tag `phase-1`). Next: Phase 2 (variance-reduction library and equal-cost harness).

## Done
### Phase 0: setup and data
- GitHub access confirmed; private repo `Prnv04/mc-lab` created; commit and push after every step via `scripts/git_step.sh` (lint, fast tests, secret check).
- Alpaca keys in `.env`; `scripts/check_keys.py` confirms read-only market-data access (SIP history works on the free plan).
- Inventory of the shared data folder in `results/data_inventory.md`; 6 dev-universe datasets imported to `data/raw/existing/` (daily OHLCV, VIX family, DGS3MO, earnings dates, OptionMetrics IV summaries, TAQ 5-minute realized measures).
- `mclab.data.download` fills the gaps (daily top-up, 2 years of Alpaca 1-minute SIP bars, VIX/rates top-up, option-chain snapshot, upcoming earnings, S&P 100/500 snapshots in `data/universe/`). Re-running downloads nothing new; `--from-scratch` rebuilds without the owner's folder; without keys it falls back to yfinance intraday and flags `short_history` in the manifest.
- `mclab.data.clean`: 500 regular sessions per ticker (2024-12-13 to 2026-12-11), 194,100 one-minute rows each, no NaNs or duplicate timestamps (asserted).
- `results/data_card.md` and `results/figures/spy_intraday_seasonality.png`: SPY U-shape ratio 1.44.

### Phase 1: MC engine and price models
- `mc/rng.py`: pseudo (PCG64), scrambled Sobol (RQMC replicates) and antithetic normals, one `(n_paths, n_dims)` interface.
- `mc/paths.py`: every generator takes the normals as input. Constructions: standard, Brownian bridge, PCA. Models: GBM (exact), GJR-GARCH with normal / Student-t / FHS innovations, Heston (Andersen QE with martingale correction, and full-truncation Euler), Merton and Bates jumps, intraday model with empirical U-shaped seasonality (`models/intraday_seasonality.py`).
- `mc/analytic.py`: Black-Scholes with Greeks, digital, discrete geometric Asian and Kemna-Vorst, Reiner-Rubinstein down-and-out with the BGK discrete-monitoring shift, Merton series, Heston COS (Fang-Oosterlee) plus a Gil-Pelaez quadrature cross-check, GBM tail probability.
- Acceptance: plain MC matches every closed form over 200 replications (grand mean within 3 SE, at least 97% of replications within 3 SE): ATM/OTM call, put, digital, geometric Asian, continuous barrier (bridge survival), discrete barrier vs BGK (with a documented 0.5% approximation allowance), GBM tail probability, Merton, Heston QE vs COS. Heston COS matches Fang-Oosterlee's published values (T = 1 and T = 10) to within 1e-6. Benchmark: `results/phase1/benchmark.json` (`experiments/phase1_benchmark.py`); 100,000 x 78 GBM and intraday paths are well under the 0.5 s target.

## Decisions
- Python 3.12 in `.venv`; exact versions pinned in `requirements.txt`.
- Shared data folder `D:\Projects\Data` (`../Data`) is read-only for this repo; reused data is copied into `data/raw/existing/`. No credentials were found in it.
- Daily bars keep Yahoo `auto_adjust=True`; when a new dividend re-scales the adjusted history (NVDA on this run), the symbol is refetched in full.
- Earnings dates: the IBES/Compustat history is kept as the base, because yfinance only returns the last few years.
- Reconcile check: 4 sessions over 0.5% (2025-04-09 tariff-pause rally; 2026-06-26 Russell reconstitution; one MSFT day). These are closing-auction effects, kept as they are.
- PLAN.md estimated ~1.2M one-minute rows per ticker for 2 years; regular-session data is ~195k (the raw pull with extended hours is ~0.24M to 0.48M). The estimate was wrong, not the data.
- The drive is exFAT, so git needed a `safe.directory` entry for this folder (same as the Volatility project).

- Phase 1: the COS truncation uses L = 24 standard deviations; FO's usual L = 12 gave a 4.5e-5 error on their own test case (fat left tail), L = 24 brings it to about 1e-8.
- Phase 1: hot loops (GBM, Brownian bridge, intraday) are parallel numba kernels; Student-t innovations use an inverse-CDF lookup table on the normals (relative error under 1e-4, exact beyond |z| > 9).
- Phase 1: Heston QE (about 2 s) and GARCH-t (about 2.7 s) for 100,000 x 78 are slower than GBM; fine for daily horizons. Port them to numba if the live forecast needs them at 5-minute steps.
- Phase 1: Heston full-truncation Euler is only tested for the martingale property, not against COS (it has a known discretization bias; it exists for MLMC in Phase 2).
- 2026-12-13: the Volatility project runs heavy jobs today (TAQ, EGARCH). Until they finish, this repo keeps simulations small and treats `D:\Projects\Data` strictly as read-only (it writes only inside this repo). Re-run `python -m mclab.data.audit` after TAQ finishes: its monthly files were still being added (last month present at import: 2025-01; later months appeared afterwards).

## Open questions
- `make` is not installed on this Windows machine. Every Makefile target is a plain command; GNU make can be installed (`winget install ezwinports.make`) if the owner wants `make ...` to work.

## Next step
- Phase 2: VR methods (antithetic, control variates, IS, stratified, QMC, MLMC, conditional MC, moment matching, CRN, AAD Greeks, LSMC, MLQMC, Hermite CV) with the equal-cost harness.

## Push log
