# Progress

## Current state (2026-12-13)
- **Phase 2 done** (tag `phase-2`). Next: Phase 3 (calibration, forecasting and accuracy). The full-size E1 run (100 replications, 2^14 paths) waits until the Volatility project's EGARCH job finishes; the committed tables are the quick configuration.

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

### Phase 2: variance-reduction library and equal-cost harness
- `vr/`: one estimator interface (`core.run`, 32 sub-batch units or a `(value, se)` pair) for plain MC, antithetic, control variates (pilot-sample betas), importance sampling (cross-entropy and Glasserman-Heidelberger-Shahabuddin), stratified (proportional and Neyman), Latin hypercube, randomized QMC (standard, Brownian bridge, PCA; 32 scramblings), moment matching and the empirical martingale correction, conditional MC (Willard for Heston, bridge survival for barriers), Hermite-chaos control variates (fixed and learned), Giles MLMC and Giles-Waterhouse MLQMC on Heston, and Longstaff-Schwartz (out-of-sample policy, optional European control variate).
- Greeks (`vr/greeks.py`, `vr/greeks_aad.py`): finite differences with and without common random numbers, pathwise, likelihood ratio, and AAD with torch autograd; AAD equals the hand-coded pathwise Greeks to 1e-10 on the same draws.
- Test problems (`vr/problems.py`): ATM and 20% OTM calls, digital, arithmetic Asian, discrete down-and-out barrier, Heston call, three tail probabilities (1-day, 10-day, rare at 4.7e-9) and an American put. References without closed forms come from `vr/reference.py` (RQMC plus control variates, 64 x 2^16 paths, cached in `results/phase2/references.json`).
- Equal-cost harness `eval/efficiency.py`: gain = (Var_MC t_MC) / (Var t) over independent replications, with an untimed warm-up per method; also bias, RMSE and an MSE-based gain.
- Acceptance:
  - unbiasedness: `tests/test_vr_unbiased.py` and `tests/test_vr_greeks.py`, 142 tests, |z| < 4 for every estimator; the documented exceptions are same-sample control variates, MLMC/MLQMC (bias bounded by the target) and LSMC (low-biased policy, checked against the Bermudan price);
  - efficiency tables render: `results/E1/gain_table.md`, `variance_ratio_table.md`, `rmse_table.md`, `greeks_table.md`, `american_table.md`;
  - QMC slope: `results/E2/slopes_table.md`, RMSE vs N slope -1.06 +/- 0.05 (bridge) and -0.98 +/- 0.07 (PCA) on the ATM call, -0.94 +/- 0.06 and -1.04 +/- 0.06 on the arithmetic Asian, against -0.51 +/- 0.04 and -0.47 +/- 0.02 for plain MC (5 seeds).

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

- Phase 2: the 1-day tail problem uses the level 0.9 (a 10% drop, p = 0.0028) instead of 0.7, which is unreachable in one day at 60% vol; a separate `tail_rare` (p = 4.7e-9) shows where plain MC sees no events (its gains are n/a).
- Phase 2: E1 reports two tables. `gain_table.md` is the wall-clock gain PLAN.md asks for; `variance_ratio_table.md` is the variance ratio at equal paths. They differ because several methods (stratified, RQMC, Hermite CV, MLMC) pay Python overhead per estimate, which dominates on the cheap one-step problems; the tail problems in particular show variance gains of 2 to 169 but wall-clock gains below 1 for everything except importance sampling.
- Phase 2: every timed method gets an untimed warm-up call first; without it, numba compilation landed in the first timing and gave spurious gains (e.g. 39 +/- 84 for antithetic on the ATM call, 1.7 +/- 0.8 with warm-up).
- Phase 2: MLMC/MLQMC estimate the weak order alpha from the level means (Giles 2008) instead of assuming 1; full-truncation Euler on the Feller-violating Heston set converges at alpha about 0.6 to 1.3. MLQMC now meets its target at eps = 0.08 and 0.04, and is slightly over at eps = 0.02 (RMSE 0.024, `results/E2/mlmc_cost.csv`).
- Phase 2: MLMC on Heston has a variance ratio of 7.8 but a wall-clock gain of 0.27, because plain MC there uses the 32-step QE scheme while MLMC runs Euler; its fair comparison is the cost-vs-accuracy curve `results/E2/mlmc_cost.png`.
- Phase 2: LSMC is compared with the Bermudan price on its 50 exercise dates (binomial 4.47787) as well as the American price (4.48669); the remaining -0.026 (-0.020 with the European control variate) is the low bias of the fitted policy.
- Phase 2: numba's on-disk cache is off; two processes reading and writing it on the exFAT drive crashed a run. Compilation costs about 1 s per process.
- Phase 2: torch is the CPU build (`--index-url https://download.pytorch.org/whl/cpu`).

## Open questions
- Cross-entropy importance sampling on the Heston call has a variance ratio of 0.004 (it is much worse than plain MC): the tilt fitted on all 64 Heston normals degenerates. It is unbiased, so it is reported as is; restricting the tilt to the price normals is a possible Phase 5 fix.
- `make` is not installed on this Windows machine. Every Makefile target is a plain command; GNU make can be installed (`winget install ezwinports.make`) if the owner wants `make ...` to work.

## Next step
- Phase 3: GARCH/GJR-t, HAR-RV-IV, Heston calibration and FHS forecasts; intraday remaining-vol scaling; CRPS-weighted ensemble; accuracy scoring with separate numerical and model error.
- After EGARCH finishes: `python experiments/e1_efficiency.py` (full size) and commit the updated `results/E1/`. After TAQ finishes: `python -m mclab.data.audit`.

## Push log
