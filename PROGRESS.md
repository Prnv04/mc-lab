# Progress

## Current state (2026-12-14)
- **Phase 4 done** (tag `phase-4`). Next: Phase 5 (experiments E3, E5, E6, E7 and the E4 rerun). The full-size E1 run (Phase 2) finished on 2026-12-13; `results/E1/` holds its tables.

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
  - full E1 run (2^14 paths, 100 replications, 5 seeds), largest wall-clock gains: control variate on the arithmetic Asian 334 +/- 114, Neyman stratification on the digital 137 +/- 24, RQMC-PCA on the arithmetic Asian 106 +/- 37, Latin hypercube on the ATM call 50 +/- 15, cross-entropy IS on the 10-day tail 31 +/- 6, conditional MC on the Heston call 20 +/- 6; for Greeks, finite differences with common random numbers gain 466 +/- 107 (call delta) over independent draws, and the likelihood ratio 484 +/- 116 on the digital delta;
  - QMC slope: `results/E2/slopes_table.md`, RMSE vs N slope -1.06 +/- 0.05 (bridge) and -0.98 +/- 0.07 (PCA) on the ATM call, -0.94 +/- 0.06 and -1.04 +/- 0.06 on the arithmetic Asian, against -0.51 +/- 0.04 and -0.47 +/- 0.02 for plain MC (5 seeds).

### Phase 3: calibration, forecasting and accuracy
- `models/panel.py`: daily panel per ticker (close-close, open-close and overnight log returns, 5-minute RV, VIX^2). RV is TAQ (owner's folder) before 2024-12-13 and our own 5-minute RV from the Alpaca bars after; on the 32 overlap days the two agree (mean ratio 0.99 to 1.01, log correlation 0.94 to 1.00).
- Forecasters (`models/`), all with zero drift and rolling refits every 21 sessions on the previous 2,500 days: GARCH(1,1)-t and GJR-GARCH-t (`garch.py`, `arch` estimates, numpy filter between refits), FHS (`fhs.py`, GJR by normal QMLE with bootstrapped residuals), HAR-RV-IV (`har.py`, OLS on levels with VIX^2), Heston (`heston.py`: chain calibration with COS, and the historical fallback used in back-tests), GBM with 63-day historical volatility as the benchmark (`gbm.py`). Tests check that no forecast changes when data on or after its day changes.
- Intraday (`models/intraday.py`): `sigma_rem^2 = var_oc * W_rem(tau) * ratio^phi`, seasonality from the previous 60 sessions only, `phi = W_done / (W_done + kappa)`; kappa = 0.2 chosen on the first 125 sessions (`results/E4/kappa_selection.csv`).
- Ensemble (`models/ensemble.py`): inverse exponentially decayed (0.94) CRPS over the previous 60 days, mixture of members.
- Forecast object (`models/forecast.py`): quantiles, P(up), VaR/ES, with `numerical_se` (replications; shrinks with draws, tested) and `model_spread` (member dispersion plus GARCH parameter uncertainty; does not shrink, tested).
- Scoring (`eval/scoring.py`): sample CRPS, KDE log score, PIT, coverage, PIT chi-square and KS, Diebold-Mariano with Newey-West.
- Heston chain calibration (`experiments/phase3_heston_chain.py`, `results/phase3/heston_chain.json`) on a new term-structure snapshot: implied-vol RMSE 2.3 to 3.4 vol points; kappa inside its bounds for 5 of 6 tickers (AMZN at the bound 15).
- E4 (`experiments/e4_accuracy.py`, `results/E4/summary.md`): 6 tickers, 500 sessions, held-out 2025-06-17 to 2026-12-11, 1-day and rest-of-day from 10:00/12:00/14:00, 5 seeds, 2,048 draws per forecast.
- Acceptance: the best model by CRPS has 80% coverage 0.810 (1d, ensemble), 0.773 (10:00, HAR-RV-IV), 0.796 (12:00, HAR-RV-IV), 0.814 (14:00, HAR-RV-IV), all within 75-85%; PIT KS distance 0.022 to 0.030. Every model beats GBM at 1 day by Diebold-Mariano (stat -2.9 to -4.1); GBM's PIT is clearly non-uniform (chi-square p 1e-11 at 1 day). Numerical error (seed std) of mean CRPS is below 0.06e-4 against differences between models of 0.1e-4 to 1.7e-4.

### Phase 4: the RL inventory advisor
- `rl/costs.py` (half-spread, linear impact `eta |u| / V`, fee; largest affordable buy), `rl/market.py` (intraday day model, simple returns so zero drift is an exact martingale; normal or Student-t innovations from the same normals), `rl/env.py` (vectorized MDP, gymnasium env, observation of 11 features), `rl/dp_solver.py` (exact DP: every integer inventory, budget and log-price grids, Gauss-Hermite expectations, numba), `rl/fqi.py` (fitted Q-iteration / LSMC on post-decision states, degree-4 polynomials, antithetic transition pairs), `rl/baselines.py` (hold, TWAP, Almgren-Chriss, myopic one-step MC), `rl/agents.py` (SB3 DQN on the 21-level grid, PPO on a continuous fraction), `rl/rollout_advisor.py` (CRN + scrambled Sobol + antithetic rollouts, HOLD unless the 90% lower bound of the gain over HOLD is above 0 and the gain above 1 USD).
- Hard constraints are enforced by projection inside `env.step` for every policy: budget (sales do not refill it by default), per-decision cap, integer shares, no shorting; flat mode forces the close-out, with buys still capped by the budget.
- `experiments/phase4_advisor.py` (`results/phase4/summary.md`): reference position 200 shares at 500 USD, budget 50,000 USD, 1.2% open-to-close volatility, 2 bp half-spread, 5-minute decisions; environments with zero drift and with a known +0.4% daily drift (buying pays and the budget binds); every policy evaluated on the same 2^14 paths; agents and FQI over 5 seeds.
- Acceptance:
  - zero-drift sanity: the DP policy never buys at any grid state or on any simulated path (test `test_zero_drift_never_buys`, and 0 USD spent in the experiment); the rollout advisor never recommends a buy there;
  - budget cap: property test over 10^5 random episodes with random settings (`test_budget_cap_never_violated`, hypothesis), and 0 violations over every policy evaluation in the experiment;
  - DP vs FQI: zero drift 94.8% of grid states agree strictly, 99.2% up to ties (0.01 USD); **drift: only 65.3% strictly, 70.9% up to ties, so the 90% target is missed there**, although the FQI policy reaches 99.99% of the DP value (546.90 vs 546.95 USD); the disagreements sit in the budget dimension, where a degree-4 polynomial cannot follow the kink of a binding budget;
  - DQN and PPO vs DP, as the share of the gap between holding and DP closed (mean +/- std over 5 seeds): zero drift DQN 0.965 +/- 0.019, PPO 0.980 +/- 0.008; drift DQN 0.917 +/- 0.052 (97.5% of the DP value), PPO 1.018 +/- 0.001 (PPO trades any integer up to the cap, the DP only the 21 grid levels). **DQN misses 95% of the gap in the drift environment** (two of five seeds are well below), though it reaches 97.5% of the value.
- Risk aversion presets (`results/phase4/gamma_check.json`): Medium gamma 1.689 gives an end-of-day P&L variance ratio of 0.503 against holding (target 0.5); High 0.021; Low 1.0 (on the reference position, costs outweigh the risk at Low and the policy holds).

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
- Phase 2: E1 reports two tables. `gain_table.md` is the wall-clock gain PLAN.md asks for; `variance_ratio_table.md` is the variance ratio at equal paths. They differ because several methods (stratified, RQMC, Hermite CV, MLMC) pay Python overhead per estimate, which dominates on the cheap one-step problems; the tail problems in particular show variance ratios up to 50 (Neyman) but wall-clock gains of about 1 or below for everything except importance sampling (20 to 31).
- Phase 2: every timed method gets an untimed warm-up call first; without it, numba compilation landed in the first timing and gave spurious gains (e.g. 39 +/- 84 for antithetic on the ATM call, 1.7 +/- 0.8 with warm-up).
- Phase 2: MLMC/MLQMC estimate the weak order alpha from the level means (Giles 2008) instead of assuming 1; full-truncation Euler on the Feller-violating Heston set converges at alpha about 0.6 to 1.3. MLQMC now meets its target at eps = 0.08 and 0.04, and is slightly over at eps = 0.02 (RMSE 0.024, `results/E2/mlmc_cost.csv`).
- Phase 2: MLMC on Heston has a variance ratio of 7.7 but a wall-clock gain of 0.21, because plain MC there uses the 32-step QE scheme while MLMC runs Euler; its fair comparison is the cost-vs-accuracy curve `results/E2/mlmc_cost.png`.
- Phase 2: LSMC is compared with the Bermudan price on its 50 exercise dates (binomial 4.47787) as well as the American price (4.48669); the remaining -0.013 (the same with the European control variate, which gains 1.3 in efficiency) is the low bias of the fitted policy (full E1 run; the quick run showed -0.026).
- Phase 2: numba's on-disk cache is off; two processes reading and writing it on the exFAT drive crashed a run. Compilation costs about 1 s per process.
- Phase 2: torch is the CPU build (`--index-url https://download.pytorch.org/whl/cpu`).

- Phase 3: Heston enters the rolling evaluation through the historical fallback (PLAN.md allows it): only one option snapshot exists, so there is no chain history to calibrate on each past day. The chain-calibrated parameters are for the live forecast.
- Phase 3: the Phase 0 option snapshot held the 12 nearest expiries (mostly weeklies), which left kappa and theta unidentified (kappa at its bound for 5 tickers). The downloader now picks up to 4 expiries within 30 days plus one per month to about 13 months; the old snapshot is kept in `data/raw/yfinance/options_nearest12/`. Calibration uses maturities of 21 to 400 days and moneyness 0.8 to 1.2; the dividend yield is implied from put-call parity.
- Phase 3: model scales (overnight share, RV-to-return-variance factors, the HAR shape) are estimated inside each training window, never on the evaluation days.
- Phase 3: forecast draws use stratified uniforms (1-D randomized QMC), so the numerical error of location-scale forecasts is negligible next to the model differences; Heston draws use antithetic QE paths and show visible seed variation.
- Phase 3: rest-of-day forecasts skip half-days and the first 20 sessions (no seasonality estimate yet).

- Phase 4: risk aversion is relative, `lam = gamma / (q0 * S0 + B_max)` per dollar, because a fixed per-dollar lambda means very different behaviour for a 1,000 USD and a 1,000,000 USD position. PLAN.md's 1e-7 / 1e-6 / 1e-5 were placeholders; `config.yaml` now holds the calibrated `risk_gamma` presets (Low / High = Medium / 10 and x 10).
- Phase 4: training and policy evaluation use the expected-P&L reward `q' S mu - cost - risk` instead of the realized `q' (S' - S) - cost - risk`. The difference is a martingale increment with mean 0 under every policy, so values and optimal policies are unchanged; it is a control variate on the reward (the reward noise drops by over 95%), and a first variance-reduction-for-RL result for E5/E6.
- Phase 4: PPO's continuous action maps to shares with a dead zone (|a| < 0.1 is HOLD) and trains with low exploration noise (log std -2.5), learning rate 1e-4 and GAE lambda 1. With the defaults PPO did worse than holding (it dithered and sold everything): exploration costs swamped value differences of a few dollars.
- Phase 4: the DP has no AR(1) signal state; the drift is a known per-interval path (0 without a validated signal). The signal module (PLAN.md 4.3) is optional and is left for Track B; the advisor's drift is 0 and its advice is risk management only.
- Phase 4: DQN's action masking is an invalid-action penalty (0.05 in scaled reward units) plus the env-side projection, as PLAN.md specifies.
- Phase 4: the rollout advisor is checked at 40 random states against the DP Q-values rather than over full episodes (each decision costs a full simulation per candidate). Zero drift: mean loss 0.0005 USD, same action as DP in 97% of states. Drift: mean loss 0.63 USD (FQI greedy 0.32 USD), because the 1 USD minimum gain makes it hold where small gains exist; that is the intended conservatism.
- Phase 4: Almgren-Chriss and TWAP liquidate to 0 by the close (they are execution schedules); in hold mode that is far from optimal, which the tables show.

## Open questions
- E4 at 10:00: HAR-RV-IV coverage is slightly low at every level (0.48 / 0.77 / 0.93 against 0.50 / 0.80 / 0.95) and its PIT chi-square rejects uniformity (p = 0.001), while the variance level is right (E[y^2] / E[sigma^2] = 1.01). The shape, not the scale, is off early in the session. Candidate fixes for the Phase 5 E4 run: seasonality from 5-minute rather than 1-minute returns, and a shape fitted per horizon on the calibration sessions.
- Cross-entropy importance sampling on the Heston call has a variance ratio of 0.011 in the full E1 run (it is much worse than plain MC): the tilt fitted on all 64 Heston normals degenerates. It is unbiased, so it is reported as is; restricting the tilt to the price normals is a possible Phase 5 fix.
- Phase 4: FQI misses the 90% agreement target in the drift environment (budget kink); DQN closes 92% of the gap there. Possible fixes: budget-aware features (`min(b / S, cap)`), more DQN steps, or Double DQN. Only worth it if E7 shows a real cost.
- `make` is not installed on this Windows machine. Every Makefile target is a plain command; GNU make can be installed (`winget install ezwinports.make`) if the owner wants `make ...` to work.

## Next step
- Phase 5: E3 (combinations), E5 (variance-reduced policy evaluation), E6 (variance-reduced policy-gradient training), E7 (advisor backtest on held-out real days with the Phase 3 forecasts), E4 rerun with the 10:00 fix, `results/SUMMARY.md`.
- After TAQ finishes in the Volatility project: `python -m mclab.data.audit`.

## Push log
