# MonteCarlo Lab: Variance-Reduced Monte Carlo + RL Trading Advisor

**Build plan for Claude Code.** Owner: Pranaav Contractor (Columbia, ELEN E6885 Reinforcement Learning, Fall 2026).

Read this whole file before writing any code. Then work through the phases in order. Each phase ends with acceptance criteria; do not start the next phase until they pass. Keep `PROGRESS.md` up to date as you go (see Section 14). **Commit and push to GitHub after every completed step** (see Section 16).

**First session checklist (do these before Phase 0's code):**
1. Check GitHub access (Section 16.1) and create the repo. If access is missing, tell the owner the single command to run and continue working locally.
2. Check `.env` for Alpaca keys. If they are missing, show the owner the signup steps in Section 4.1 and **continue with the no-key fallbacks**; never sit idle waiting for keys.
3. Create `PROGRESS.md` and make the first commit and push.

---

## 0. Context, deadline and scope

- This repo is two things at once:
  1. The **final project for ELEN E6885 (Reinforcement Learning)**. The report is due **Wednesday, Dec 16, 2026** (5-page ICML double-column paper plus a public GitHub repo whose results are reproducible). Grading: Contribution 20%, Novelty 20%, Writing 20%, Completion 40%.
  2. A **long-term personal product**: a live, invite-only web app for daily market use, and a resume project.
- Work started Sunday, Dec 13. The market is closed on Sunday, so all development before Monday's open must use **historical data and a Replay Mode** (Section 9.5).
- **Reuse first, then download the gaps.** The owner will share a folder from an earlier volatility project in the Claude Code chat. Inventory it first (Phase 0, step 2), reuse every dataset and any piece of code that meets this plan's needs, and download only what is missing or too short. The download code must still be able to rebuild everything from scratch (`make data`), so the results stay reproducible from a clean clone.
- **The course requires reinforcement learning.** A pure Monte Carlo variance-reduction study is not enough on its own. The RL core is the **intraday inventory advisor**: an MDP solved by dynamic programming, fitted Q-iteration and deep RL inside a Monte Carlo market simulator. A second RL contribution applies variance reduction to RL itself: policy evaluation and policy-gradient estimation. See Section 2.
- **Two tracks.**
  - **Track A, course deliverable** (must be finished by the end of Tuesday, Dec 15): Phases 0 to 6, plus the minimal UI in Phase 7a. Everything must run from historical data and Replay Mode.
  - **Track B, product** (after Dec 16): live data, multi-user auth, hosting, S&P 500 scale and UI polish (Phases 7b to 10).

### Honesty rules (non-negotiable)
- Variance reduction reduces **simulation error** (the numerical error of the Monte Carlo estimate). It does **not** reduce **model error** (whether the model of the market is right). The app and the paper must always report both, separately.
- "Accurate" means **calibrated**: the predicted distributions must match realized outcomes, judged by coverage, PIT and CRPS (Section 6). It does not mean "predicts direction". Short-horizon direction is close to unpredictable; never claim otherwise without out-of-sample evidence.
- Every number in the README, the UI's accuracy page or the paper must be produced by a script in `experiments/` that writes to `results/`. Never type a result by hand, and never invent one.
- The app is an **advisor only**. It must never place orders, connect to a broker trading endpoint or store brokerage credentials. Show "Educational tool, not financial advice" on every page that makes a recommendation.

---

## 1. What we are building (one paragraph for the README)

MonteCarlo Lab simulates thousands of possible price paths for a stock from now until the market close (or a longer horizon). It uses volatility models calibrated to live data, the VIX and option prices, and applies a library of variance-reduction techniques so the estimates are precise at low compute cost. On top of the simulator, a reinforcement-learning advisor takes the user's current holdings, a **maximum buy budget in USD** and the live price. Every 1 to 5 minutes it recommends how many shares to buy, sell or hold to maximize risk-adjusted expected profit by the end of the trading session. A Variance Reduction Lab page visualizes each technique racing against plain Monte Carlo at equal compute cost.

---

## 2. Research contributions (these drive the paper's novelty section)

1. **Equal-cost benchmark of 6 classical and 7 modern variance-reduction methods** on financial estimators with exact answers. Efficiency is normalized by measured wall-clock time, with error bars from independent replications. Combinations are also studied (for example QMC + Brownian bridge + control variate, or MLMC + QMC).
2. **Variance reduction for RL.** Take the classical Monte Carlo variance-reduction tools to RL in a trading MDP:
   - (a) policy evaluation with common random numbers (CRN), antithetic and randomized-QMC rollouts, and control variates;
   - (b) policy-gradient training (REINFORCE/PPO) with RQMC + antithetic rollouts and control-variate baselines (a baseline in policy gradient *is* a control variate; state and use this equivalence);
   - (c) importance sampling for off-policy evaluation of trading policies.
   Measure the variance of the value and gradient estimates, and the sample efficiency of training.
3. **MC-simulator-based RL advisor for intraday inventory.** A risk-aware MDP with transaction costs and a **hard user budget cap**. It is solved by exact DP on a grid (ground truth), fitted Q-iteration/LSMC (approximate DP), DQN and PPO, and compared against Almgren-Chriss, TWAP and hold baselines **on held-out real trading days**. Live decisions use **rollout policy improvement with CRN**: every candidate trade is evaluated on the *same* simulated paths, so differences between actions are estimated with very low variance.
4. **A CRPS-weighted ensemble of volatility models** (GARCH-t, HAR-RV-IV, Heston, filtered historical simulation) with an explicit split between numerical error and model error in every forecast.

---

## 3. Tech stack

Pin exact versions in `requirements.txt` / `package.json`; record what you installed in `PROGRESS.md`.

**Python 3.11+ (quant core, RL, API)**
- `numpy`, `scipy` (including `scipy.stats.qmc.Sobol` with scrambling), `numba` (JIT for path loops), `pandas`, `pyarrow`, `duckdb`
- `arch` (GARCH family), `statsmodels` (HAR regression, tests)
- `torch` (deep RL; autograd for AAD Greeks), `gymnasium`, `stable-baselines3` (DQN, PPO, SAC)
- Data: `alpaca-py` (historical and live US equities), `yfinance` (VIX family, option chains, fallback prices), `fredapi` or the FRED CSV endpoint (risk-free rate), `pandas_market_calendars` (NYSE sessions and holidays)
- API: `fastapi`, `uvicorn`, `pydantic`, `apscheduler`, `websockets`; storage: SQLite for development, Postgres for hosting; `redis` is optional (Track B)
- Testing and quality: `pytest`, `hypothesis`, `ruff`, `mypy` (lenient)

**Frontend**
- Next.js (App Router) + TypeScript + Tailwind CSS + shadcn/ui + Framer Motion
- Charts: TradingView `lightweight-charts` (live price and candles); Apache ECharts (fan charts, histograms, heatmap, convergence plots); a Canvas 2D layer for animated Monte Carlo path "rain"
- Fonts: Inter (UI); JetBrains Mono with tabular numbers (prices)

**Infrastructure:** Docker Compose (`api`, `worker`, `web`, `db`). GitHub repository with Actions running tests.

---

## 4. Inputs required

### 4.1 From the user (ask once, then store in `.env` or the app settings)
| Input | Purpose | Notes |
|---|---|---|
| GitHub access (`gh` CLI logged in) | automatic commit and push after every step | See Section 16.1. |
| `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` | 1-minute history (2+ years) and live prices | Free **paper-trading** account; no funding needed. The free plan gives a real-time IEX feed (websocket limited to 30 symbols), full-market SIP history except the latest 15 minutes, and 200 API calls per minute. |
| `FINNHUB_API_KEY` (optional) | backup live trades, earnings calendar | Free tier: 60 calls/min, websocket up to 50 symbols, personal use. |
| Advisor settings (per user, per holding) | MDP constraints | See 4.3. |

No other keys are needed: the risk-free rate comes from FRED's public CSV endpoint and the VIX family, daily prices and option chains from yfinance.

**Alpaca account: the owner creates it, Claude Code guides.** Signing up means accepting Alpaca's terms, verifying an email address and entering personal details, so Claude Code must **not** try to create the account, fill in signup forms or handle the owner's personal data. Instead, when the keys are missing, print these steps and keep working with the fallbacks:
1. Go to `https://alpaca.markets` and choose **Sign up**; register with an email address and verify it.
2. Choose the **paper trading** (paper-only) account; skip funding and live-account verification, they are not needed.
3. In the paper trading dashboard, open **API Keys** and click **Generate New Keys**.
4. Copy the Key ID and Secret into `.env` as `ALPACA_API_KEY=` and `ALPACA_SECRET_KEY=` (the secret is shown only once).
5. Tell Claude Code "keys added". It then runs `make check-keys` (a read-only market-data request) and continues the intraday download.

The keys are used **only for market data**. Never call Alpaca's trading or order endpoints, not even on the paper account.

**Data licensing:** free data tiers are for personal use. Before sharing the hosted app with other people, check the provider terms. Keep the app invite-only and label prices with their feed (IEX) and delay.

### 4.2 Market inputs the system pulls
| Input | Source | Used for |
|---|---|---|
| Daily OHLCV, split/dividend adjusted, 15 years | yfinance (no key); Alpaca daily bars as a cross-check | GARCH, HAR, backtests, beta |
| 1-minute bars, 2+ years, for the development universe | Alpaca historical (SIP feed); **fallback without keys:** yfinance 1-minute (last ~30 days) and 5-minute (last 60 days) | intraday volatility seasonality, realized volatility, the RL environment, replay |
| Live trades and quotes, bid-ask spread | Alpaca websocket (IEX) + snapshots | live state, spread cost |
| VIX, VIX9D, VIX3M (and VVIX) | yfinance `^VIX`, `^VIX9D`, `^VIX3M`, `^VVIX` | implied-volatility level and term structure, regime |
| Option chains (strikes, IV, bid/ask) | yfinance (delayed; **current snapshot only**, free historical chains do not exist, so a daily job saves a snapshot to build history over time) | Heston calibration, implied volatility, option-pricing tab |
| Risk-free rate | FRED `DGS3MO` via the public CSV `https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO` (no key) | discounting, risk-neutral drift |
| Dividend yield, earnings dates | yfinance / Finnhub | drift adjustment; flag earnings days as high-risk |
| SPY intraday | Alpaca | market factor, beta, the signal model |
| Constituents: S&P 100, S&P 500 | Wikipedia tables via `pandas.read_html` (cache as CSV, commit a dated copy as fallback) | universe selection |
| NYSE calendar | `pandas_market_calendars` | sessions, half days, holidays |

### 4.3 Advisor inputs (per holding, editable in the UI)
| Setting | Default | Meaning |
|---|---|---|
| Ticker | none | any symbol in the universe |
| Current shares held `q0` | none | integer, 0 or more (shorting off by default) |
| **Max buy budget (USD)** `B_max` | **required** | **Hard cap on the total dollar value the advisor may suggest buying during the session.** The cumulative cost of suggested buys, including estimated costs, never exceeds `B_max`. With `B_max = 0` the advisor can only hold or sell. |
| Max shares per suggestion | 25% of position or budget | per-interval trade cap, to avoid huge single orders |
| Decision interval | 5 min | user chooses 1 to 5 min |
| End-of-day mode | `hold` | `hold` (keep shares overnight, mark to market at close) or `flat` (must hold `q0` or 0 shares by the close; the user picks the target) |
| Risk aversion `lambda` | medium | Low/Medium/High, mapped to numbers (Section 7.2) |
| Cost assumptions | from the live spread | half-spread + per-share fee (0 by default) + impact |
| Allow short selling | off | if off, holdings stay at 0 or more |

---

## 5. Repository structure

```
mc-lab/
  PLAN.md  CLAUDE.md  PROGRESS.md  README.md  .env.example  docker-compose.yml  Makefile
  config/config.yaml                # universe, horizons, budgets, model and VR settings
  data/raw/ data/processed/ data/cache/      # git-ignored except small samples
  data/manifest.json             # committed: what was downloaded, sources, date ranges, row counts, checksums
  scripts/       # check_secrets.py, git_step.sh (commit + push), check_keys.py
  src/mclab/
    data/        # download.py (CLI), sources/{alpaca,yfinance,fred,wikipedia}.py, clean.py, audit.py, calendars, universe
    models/      # gbm, garch, har, heston, jumps, fhs, intraday_seasonality, ensemble, signal
    mc/          # rng, paths, brownian_bridge, payoffs, analytic (BS, geometric Asian, barrier, Heston COS)
    vr/          # antithetic, control_variates, importance, stratified, qmc, mlmc,
                 # conditional, moment_matching, crn, greeks_aad, lsmc, mlqmc, hermite_cv
    rl/          # env (gymnasium), costs, dp_solver, fqi, dqn, ppo, baselines, rollout_advisor, vr_rl
    eval/        # scoring (CRPS, PIT, coverage, DM test), backtest, efficiency
    api/         # fastapi app, routes, websocket hub, schemas
    workers/     # ingest, forecast, advisor, scheduler, replay
  experiments/   # E1..E7 scripts; each writes results/<exp>/*.csv|json|png
  results/
  tests/
  web/           # Next.js app
  paper/         # left for later (ICML template)
```

---

## 6. Phases

### Phase 0: Setup and data download (Track A, about 3 h)
1. Create the repo layout, virtual environment, `requirements.txt`, `ruff`, `pytest`, `.gitignore` (with `.env`, `data/raw/`, `data/processed/`, `data/cache/`), `.env.example`, `config/config.yaml`, the GitHub repo and the commit/push helper (Section 16). Commit and push.
2. **Inventory the owner's existing volatility-project folder** (shared in the chat; ask for its path if it has not been given). Do not modify the original; copy what you reuse.
   - List every data file: format, symbols, frequency (daily, 1-minute, 5-minute...), date range, row count, time zone, whether prices are split/dividend adjusted (look for unexplained jumps above 40%), missing values and duplicates.
   - List reusable code (loaders, realized-volatility functions, GARCH/HAR fits, VIX handling) and judge each piece: reuse as is, adapt, or rewrite. Reused code must get tests like everything else.
   - Compare against the requirements in Section 4.2 and write `results/data_inventory.md`: a table of each required dataset with status **present / partial (what is missing) / absent**, and the action taken.
   - Import the reusable datasets into the standard layout (`data/raw/existing/...`, converted to parquet) and record them in `data/manifest.json` with `source: "owner_volatility_project"`.
   - Raw data stays git-ignored; commit only the inventory, the manifest and any reused code. Never commit keys or credentials that may be in the old folder; if any are found, tell the owner instead of copying them.
3. **Write the data download module** `src/mclab/data/download.py`, a CLI used by `make data`. It **fills the gaps found in step 2** (missing symbols, missing date ranges, missing datasets) and can also rebuild everything from scratch with `--from-scratch`:
   ```
   python -m mclab.data.download --universe dev|sp100|sp500 --what daily,intraday,vix,rates,options,earnings,constituents --start 2011-01-01 [--end today] [--interval 1Min]
   ```
   Requirements:
   - **Sources:** one module per source in `data/sources/`:
     - `yfinance`: daily adjusted OHLCV; `^VIX`, `^VIX9D`, `^VIX3M`, `^VVIX`, `^GSPC`; option chains; earnings dates; dividends and splits;
     - `alpaca`: 1-minute bars with `adjustment="all"` and `feed="sip"`, end time at least 16 minutes before now (the free-plan rule);
     - `fred`: the `DGS3MO` CSV;
     - `wikipedia`: S&P 100 and S&P 500 constituents.
   - **Fallback chain:** for intraday, use Alpaca if the keys exist; otherwise yfinance 5-minute bars (60 days) and 1-minute bars (30 days), with a clear warning in the logs and in `manifest.json` that the intraday history is short.
   - **Incremental and idempotent:** re-running only fetches missing date ranges; store partitioned parquet `data/raw/<source>/<dataset>/symbol=XXX/year=YYYY/`.
   - **Robust:** a rate limiter (Alpaca at most 180 calls/min, yfinance polite delays), retries with exponential backoff, chunked date ranges (Alpaca: up to 10,000 bars per page; follow `next_page_token`), resumable after interruption, progress bars, logging to `logs/download.log`.
   - **Validated:** schema checks (no negative prices, high at least max(open, close), volume at least 0); no duplicate timestamps; timezone-aware UTC timestamps converted to America/New_York for sessions.
   - **Manifest:** write `data/manifest.json` (committed) with, for each dataset, its source, symbols, date range, row count and a checksum, so results are reproducible.
   - **Constituents:** save a dated CSV snapshot to `data/universe/` and commit it, so the universe stays fixed even if Wikipedia changes.
4. **Development universe:** `SPY, AAPL, MSFT, NVDA, AMZN, JPM` (liquid, varied). Make sure these exist, downloading only what the existing folder lacks:
   - daily bars from 2011 (about 15 years);
   - 1-minute bars for the last 2+ years;
   - VIX, VIX9D, VIX3M, VVIX and DGS3MO;
   - today's option chains;
   - earnings dates.
   Size check: about 1.2M one-minute rows per ticker for 2 years, which is fine on a laptop.
5. `scripts/check_keys.py` (`make check-keys`): a read-only Alpaca market-data request (the latest SPY bar) that reports "keys OK" or the exact error. Never prints the keys.
6. **Clean** (`data/clean.py`) into `data/processed/`:
   - regular session only (09:30 to 16:00 ET) via `pandas_market_calendars`, half days handled;
   - minutes without trades forward-filled within the session only (volume set to 0);
   - daily and intraday prices reconciled (the close of the last minute bar vs the daily close within 0.5%; log any mismatches).
7. **Data card** `results/data_card.md`: sources, ranges, row counts, missing data, adjustment method, and the known **survivorship bias** (current constituents only), stated as a limitation.

**Acceptance:**
- `results/data_inventory.md` lists every required dataset as present, partial or absent, with the action taken;
- `make data` reuses the existing data, downloads only the gaps, and also runs end to end from a clean clone with `--from-scratch`, with or without Alpaca keys (fallback mode is clearly flagged);
- re-running it downloads nothing new;
- the manifest and the data card exist; there are no NaNs or duplicate timestamps in the processed bars;
- a sanity plot of SPY intraday volatility seasonality shows the expected U-shape.

### Phase 1: Monte Carlo engine and price models (Track A, about 5 h)
1. `mc/rng.py`: one interface for (a) pseudo-random numbers (`numpy` PCG64 with a seed), (b) scrambled Sobol (`scipy.stats.qmc.Sobol(scramble=True)`, n = 2^m, R independent scramblings), (c) antithetic pairs. Every generator returns standard normals of shape `(n_paths, n_dims)` via the inverse CDF.
2. `mc/paths.py`: vectorized and numba-JIT path generators that take the normals as *input*, so every VR method can control them:
   - path construction: `standard`, `brownian_bridge`, `pca` (these matter for QMC);
   - **GBM**: exact log-Euler steps.
   - **GARCH(1,1) / GJR-GARCH with Student-t or filtered historical simulation (FHS)** innovations: simulate the variance recursion.
   - **Heston**: Andersen QE scheme, plus a full-truncation Euler variant for MLMC.
   - **Merton / Bates jumps**: compound Poisson log-normal jumps.
   - **Intraday model**: per-minute volatility `sigma_t = sigma_day * s(minute_of_day)`, where `s` is the empirical U-shaped seasonality normalized so the variance over the session equals the day's forecast variance. Use zero drift intraday by default (see the signal module in 6.4).
3. `mc/analytic.py`: closed-form references for testing:
   - Black-Scholes call/put/digital with Greeks;
   - geometric-average Asian (Kemna-Vorst);
   - continuously monitored down-and-out barrier (Reiner-Rubinstein) with the Broadie-Glasserman-Kou correction for discrete monitoring;
   - Heston European prices via the COS method (Fang-Oosterlee);
   - GBM tail probability `P(S_T < K)`.
4. Performance target: 100,000 paths x 78 steps (5-minute steps to the close) in **under 0.5 s** on a laptop CPU. Add a benchmark test.

**Acceptance:**
- plain-MC prices match every closed form within 3 standard errors (tested over 200 replications);
- the Heston COS price matches published reference values to 1e-4;
- the performance benchmark passes.

### Phase 2: Variance-reduction library and equal-cost harness (Track A, about 6 h)
Each method is a function: `(model, payoff, budget, seed) -> Estimate(value, stderr, n_used, wall_time, extra)`. "Budget" is either a fixed number of normal draws or a fixed wall-clock time; implement both and default to wall-clock.

**Efficiency metric:** `gain = (Var_MC * t_MC) / (Var_VR * t_VR)`, measured from 100 independent replications (for RQMC: R = 32 scramblings per replication). Also report RMSE against the closed form at equal cost.

The six required methods:
1. **Antithetic variates:** use `(Z, -Z)`; the estimator is the pair average and counts as 2 paths of cost. Document when it fails (non-monotone payoffs such as straddles).
2. **Control variates:** `Y_cv = Y - beta (X - E[X])`, with the optimal `beta` from a separate pilot sample (to avoid bias) and multiple controls via OLS. Controls to include:
   - discounted `S_T` (known mean);
   - the geometric Asian price for the arithmetic Asian;
   - the Black-Scholes price under the same normals for Heston;
   - **delta-hedging martingale controls** (Clewlow-Carverhill).
3. **Importance sampling:** a mean shift `Z ~ N(theta, I)` with likelihood ratio `exp(-theta.Z + |theta|^2/2)`. Choose `theta` (a) by the Glasserman-Heidelberger-Shahabuddin optimal-drift problem (maximize `log payoff(z) - |z|^2/2`) and (b) by adaptive cross-entropy. Use it for deep out-of-the-money calls, digitals, and tail probabilities/VaR/ES.
4. **Stratified sampling:** stratify the terminal Brownian value `W_T` into K equiprobable strata (inverse CDF of stratified uniforms), fill each path with a Brownian bridge conditional on `W_T`, and allocate samples proportionally and with Neyman allocation (from a pilot). Include Latin hypercube sampling as a variant.
5. **Quasi-Monte Carlo:** scrambled Sobol (randomized QMC, so error bars are valid) with `standard`, `brownian_bridge` and `pca` path construction. Show that the Brownian bridge or PCA beats the standard construction because it reduces the effective dimension.
6. **Multilevel Monte Carlo (Giles):** for Heston and path-dependent payoffs. Levels have step `h_l = h_0 / M^l` (M = 2 or 4) with coupled coarse/fine Brownian increments. Estimate `V_l` and `C_l`, allocate `N_l proportional to sqrt(V_l / C_l)`, and add levels until the estimated bias is below `eps/sqrt(2)`. Report the cost against `eps` curve; the target is about `eps^-2 (log eps)^2` or better.

Also implement these industry and state-of-the-art methods (banks, market makers and quant funds use most of them):

7. **Conditional Monte Carlo / Rao-Blackwellization:**
   - Heston: conditional on the variance path, `S_T` is log-normal, so use the Black-Scholes formula with adjusted spot and volatility (Willard; Romano-Touzi);
   - barriers: apply the Brownian-bridge crossing probability between monitoring dates.
8. **Moment matching / empirical martingale correction** (Duan-Simonato): fix the sample mean and variance of the normals; force the discounted paths to be martingales.
9. **Common random numbers (CRN):** for finite-difference Greeks and for comparing strategies or policies on identical scenarios. This powers the live advisor.
10. **Pathwise and likelihood-ratio Greeks, plus AAD** (adjoint algorithmic differentiation) via `torch` autograd over the path generator. Compare against bump-and-revalue in accuracy and cost.
11. **Least-squares Monte Carlo (Longstaff-Schwartz)** for American puts, with the European put as a control variate. This is approximate dynamic programming, the bridge to the RL part.
12. **Multilevel QMC (MLQMC):** MLMC with scrambled Sobol at each level.
13. **Hermite polynomial-chaos control variates** (the novel item here): Hermite polynomials `H_k(W_T / sqrt(T))` and `H_j(Z_i)` have known mean 0, so they serve as many cheap control variates fitted by OLS. Compare with a small learned (regression) control variate.

**Test estimators (exact answers available):** European call (ATM and 20% OTM), digital, arithmetic Asian (reference: geometric control variate with 10^8 RQMC paths, cached), discrete down-and-out barrier, Heston European (COS), GBM tail probability `P(S_T < 0.7 S_0)` at 1 day and 10 days, American put (reference: binomial tree with 10,000 steps).

**Acceptance:**
- every estimator is unbiased: a z-test against the exact value over replications has |z| below 4, except for the documented small bias of same-sample control variates and of LSMC;
- the efficiency table renders;
- QMC shows a convergence slope of about -1 against plain MC's -1/2 on the log-log plot.

### Phase 3: Calibration, forecasting and accuracy (Track A, about 5 h)
1. **Volatility forecasts:**
   - GARCH(1,1)-t and GJR-GARCH-t on daily log returns (`arch`);
   - HAR-RV-IV: `RV_{t+1} = b0 + b_d RV_d + b_w RV_w + b_m RV_m + b_iv VIX^2_t`, with RV from 5-minute returns;
   - Heston calibrated to the option chain (least squares on IV, COS pricer), with historical fallback;
   - FHS bootstrap.
2. **Intraday volatility:** `sigma_remaining = sqrt(sum over the remaining minutes of sigma_day^2 s(m)^2)`, where `sigma_day` comes from the chosen forecast. Scale it intraday by the ratio of realized to expected volatility so far today (a shrunk update).
3. **Ensemble:** weight models by an exponentially decayed inverse CRPS over the last 60 days.
4. **Drift:** risk-neutral `r - q` for option pricing; **zero** for intraday forecasts. A non-zero drift comes only from the gated signal module (6.4).
5. **Accuracy evaluation (rolling, out of sample, no look-ahead):** on the 6-ticker development universe over the last 2 years, at 1-day and rest-of-day horizons (forecasts made at 10:00, 12:00 and 14:00), report:
   - CRPS and log score;
   - coverage of the 50/80/95% intervals;
   - PIT histograms;
   - the Diebold-Mariano test against GBM with historical volatility.
6. **Error decomposition** in every forecast object: `numerical_se` (Monte Carlo standard error after VR) and `model_spread` (the dispersion across ensemble members and parameter uncertainty).

**Acceptance:** the best model's 80% interval coverage is between 75% and 85% on held-out data, and its PIT is roughly uniform. Report this honestly even if it fails, and fix the model rather than the metric.

### Phase 4: The RL inventory advisor (Track A core, about 8 h)

#### 4.1 MDP
- **Time:** from the current decision time to 16:00 ET in steps of `dt` (1 to 5 min). Episode length `N = remaining minutes / dt`.
- **State `s_t`:**
  - time remaining `tau`;
  - inventory `q_t` (shares) and the **remaining buy budget `b_t` (USD)**;
  - log price relative to the open;
  - realized volatility so far and the forecast `sigma_remaining`;
  - VIX level and change;
  - spread (in basis points);
  - SPY return today;
  - signal-model mean and confidence (0 if the signal is disabled);
  - MC forecast summaries (quantiles of the rest-of-day return).
- **Action `u_t`:** shares to trade (+ buy, - sell). DQN uses a discrete grid: `{-max_sell, ..., 0, ..., +max_buy}` in at most 21 levels. PPO uses a continuous fraction.
- **Hard constraints (enforced by an action mask or projection in the env, never only by a penalty):**
  - **Budget cap:** buys require `u_t * ask_t * (1 + cost) <= b_t`, and then `b_{t+1} = b_t - spend_t`. Sales **do not** refill the budget by default (config `recycle_sale_proceeds: false`), so the cumulative suggested buying never exceeds `B_max`.
  - per-interval cap: `|u_t| <= max_shares_per_suggestion`;
  - no shorting unless enabled: `q_{t+1} >= 0`;
  - integer shares;
  - `flat` mode: the terminal inventory must equal the user's target (forced liquidation at the close, with cost).
- **Execution price:** `S_t * (1 + sign(u) * (half_spread + eta * |u| / V_t))` plus a per-share fee. Here `V_t` is the expected volume of the interval (from the volume seasonality) and `eta` is calibrated conservatively.
- **Reward (mean-variance, Almgren-Chriss style):**
  `r_t = q_{t+1}(S_{t+1} - S_t) - cost(u_t) - lambda * q_{t+1}^2 * sigma_t^2 * S_t^2 * dt`.
  - Terminal reward: mark to market (`hold` mode) or forced liquidation (`flat` mode).
  - `lambda` presets: Low / Medium / High = 1e-7 / 1e-6 / 1e-5 per dollar. Calibrate them so that "Medium" halves the variance of end-of-day P&L relative to holding, in the GBM case.
- **Expected behaviour to verify:** with a zero-drift model, the optimal policy **holds or reduces risk and never "buys for profit"**. A trade only appears when the signal model gives a validated edge larger than costs. Assert this in tests. It is the key sanity check, and it is also the honest message for users.

#### 4.2 Solvers (all trained and evaluated in the MC simulator)
1. **Exact DP (ground truth):** backward induction on a discretized grid (`tau`, `q`, `b` coarse, signal state as an AR(1) chain) under the GBM/intraday model. Compute expectations with VR (Gauss-Hermite quadrature or RQMC).
2. **Fitted Q-Iteration / LSMC (approximate DP):** regression on polynomial or tree features of `(tau, q, b, signal, sigma)`.
3. **DQN** (discrete, SB3), with action masking via an invalid-action penalty plus env-side projection.
4. **PPO** (continuous fraction, SB3).
5. **Baselines:** hold; TWAP to the target; Almgren-Chriss closed-form trajectory; myopic one-step MC (buy or sell if the one-interval expected gain exceeds the cost).
6. **Rollout advisor (the live method):** for each candidate action `u` in the masked grid, simulate the same `n` paths (CRN + RQMC + antithetic) forward under the base policy (the DP or FQI policy) and estimate `Q(s, u)` with confidence intervals from paired differences against `u = 0`. Recommend `argmax Q`, but **only if the improvement over HOLD is statistically significant** (lower 90% CI bound above 0) **and** larger than a minimum dollar threshold. Otherwise recommend HOLD.

#### 4.3 Signal module (optional and gated, connects to the owner's long-term S&P 500 intraday project)
- **Features:** last k one-minute returns; VWAP deviation; quote imbalance (if available); SPY return; VIX change; time of day.
- **Model:** ridge regression and LightGBM predicting the next-interval return mean and quantiles.
- **Gate:** the signal is enabled per ticker only if a walk-forward test over at least 60 days shows an out-of-sample information coefficient with t-stat above 2 **after costs**. Otherwise the drift is 0 and the UI says "No edge detected; advice is risk management only."

**Acceptance:**
- DP and FQI policies agree on more than 90% of grid states;
- the zero-drift sanity test passes;
- the budget cap is never violated in 10^5 random episodes (property test with `hypothesis`);
- DQN and PPO reach at least 95% of the DP value in the GBM environment.

### Phase 5: Experiments for the paper (Track A, about 4 h compute)
All experiments use 5 seeds and report mean +/- std (like the sample paper). Each writes CSV, JSON and PNG files to `results/E*/`.

| ID | Experiment | Output |
|---|---|---|
| E1 | VR efficiency at equal wall-clock: 13 methods x 8 estimators | efficiency-gain table; RMSE table |
| E2 | Convergence: RMSE vs cost on log-log axes (MC, antithetic, CV, QMC-BB, MLMC, MLQMC) | figures and fitted slopes |
| E3 | Combinations: QMC+BB+CV, IS+CV, MLMC+QMC, conditional MC + QMC | table |
| E4 | Forecast accuracy by model across tickers and horizons | CRPS, coverage, PIT, DM tests |
| E5 | Variance-reduced **policy evaluation**: value of a fixed policy, plain MC vs CRN/antithetic/RQMC/CV; also importance sampling for off-policy evaluation | variance ratios |
| E6 | Variance-reduced **policy-gradient training**: REINFORCE/PPO with plain rollouts vs RQMC + antithetic + CV baseline | learning curves, gradient variance, episodes to 95% of the DP value |
| E7 | Advisor backtest on **held-out real days** (last 60 sessions, 6 tickers, fixed `B_max`, real 1-minute bars, costs from spreads) | mean P&L, std, Sharpe, CVaR95, max drawdown vs baselines; paired bootstrap CIs |

Write `results/SUMMARY.md` automatically from these files.

### Phase 6: Backend API and workers (Track A minimal, Track B full)
- **FastAPI routes:**
  - `GET /universe`
  - `GET /quote/{ticker}`
  - `GET /forecast/{ticker}?horizon=eod|1d|1w|1m&model=ensemble&n=...` returns quantile fan, terminal histogram, P(up), VaR/ES, `numerical_se` and `model_spread`
  - `POST /lab/run` (VR race; streams progress)
  - `POST /advisor/session` (holdings and settings incl. `B_max`)
  - `GET /advisor/{session}/recommendation`
  - `GET /accuracy`
  - `WS /stream` pushes price ticks, forecast refreshes and recommendations
- **Workers (APScheduler, NYSE-calendar aware):**
  - `ingest` (Alpaca websocket for active symbols, at most 30; batched snapshots for the rest of the universe every 60 s, within 200 calls/min);
  - `forecast` (S&P 100 every 5 min during the session; on demand for others, cached 5 min);
  - `advisor` (every user's interval: 1 to 5 min);
  - `replay`.
- Persist every recommendation together with the state and the outcome observed later (paper-trading log) for the accuracy page.

### Phase 7a: Minimal UI for the course demo (Track A, about 6 h)
Pages: Home, Stock (fan chart + distribution), VR Lab, Advisor (working in Replay Mode). Use the design system in Section 9 from the start, so 7b only adds pages and polish.

### Phase 7b to 10 (Track B, after Dec 16)
- **7b:** full UI (all pages in Section 9).
- **8:** live data hardening (reconnects, stale-data banners, market-closed states, half days).
- **9:** auth: invite-only accounts (NextAuth email magic link or an invite code + password), per-user holdings, rate limits.
- **10:** deployment: Docker Compose on a small VPS, HTTPS, nightly recalibration job, monitoring/log alerts, backups; universe scaled to the S&P 500 (on-demand forecasts).

---

## 7. Universe strategy (decided)

1. **Development and paper:** 6 tickers (SPY, AAPL, MSFT, NVDA, AMZN, JPM). Build everything ticker-agnostic from day one: no hard-coded symbols outside `config.yaml`.
2. **First live version:** **S&P 100**. It is liquid, the heatmap stays readable, and forecasting all 100 every 5 minutes is cheap.
3. **Then the S&P 500:** selectable from a search box, forecast **on demand** (cached), heatmap from batched snapshots. The live websocket stream is reserved for the symbols users are viewing or holding.

---

## 8. Performance and compute rules
- Default live forecast: 2^14 to 2^16 RQMC paths with Brownian bridge + control variate; target under 1 s per ticker per refresh.
- Precompute the intraday seasonality, model fits and policies nightly; live work only updates the state and re-simulates.
- Never block the API on simulation; run it in a worker and push results.

---

## 9. UI and UX design

### 9.1 Theme: "market glow"
- Dark trading-terminal base: background `#0A0E13`, surfaces `#111821`, borders `#1E2833`, text `#E6EDF3`, muted `#8B98A5`.
- **Background glow** reacts to the market: a soft radial gradient behind the content, **green (`#16A34A`) when the selected stock or portfolio is up on the day, red (`#DC2626`) when down**. Intensity scales with the size of the move (capped), with a slow 1.5 s transition and a neutral slate color when flat or closed.
- Never rely on color alone: always show +/- signs, up/down arrows and labels (colour-blind safe).
- Numbers in JetBrains Mono with tabular figures; every card heading uses plain-English labels ("Where SPY may close today") with an info tooltip explaining the math.

### 9.2 Pages
1. **Home (`/`):** what the project is, in three sentences; a live hero animation of Monte Carlo paths fanning out from the current SPY price; three cards (Simulate, Reduce variance, Get advice); a "How it works" scroll section (paths, variance reduction, RL advisor) with small diagrams; disclaimer.
2. **Market (`/market`):** S&P 100 (later S&P 500) heatmap sized by market cap and colored by day change; VIX gauge with term structure (VIX9D/VIX/VIX3M) and a regime label (calm / normal / stressed); table of P(up by close) and expected range per stock.
3. **Stock (`/stock/[ticker]`):**
   - live price chart with an **MC fan chart to the close** (5/25/50/75/95% bands);
   - animated path playback ("Run 1,000 paths" button: paths stream in, then collapse into the fan);
   - terminal-price histogram with the current price marked;
   - stat cards: P(up), expected range, VaR/ES, forecast volatility, VIX-implied move;
   - **error badge:** "Simulation error +/- $0.003 | Model uncertainty +/- $1.85";
   - horizon tabs (Today, 1W, 1M) and a model selector;
   - an Options tab (MC price vs market vs Black-Scholes, Greeks via AAD);
   - "Yesterday's forecast vs what happened" mini-chart.
4. **Advisor (`/advisor`):**
   - holdings form: ticker, shares, **Max buy budget (USD)**, interval 1 to 5 min, end-of-day mode, risk level, allow shorting;
   - per-holding card with a large action pill: **BUY 12 / SELL 30 / HOLD**, the expected change in end-of-day P&L with its 90% CI, **budget remaining ($ used / $ max, progress bar)**, a countdown to the next update and the reason in one line ("Signal edge +4.1 bps exceeds cost 2.3 bps");
   - timeline of past suggestions against realized prices;
   - distribution of end-of-day P&L under "follow advice" vs "hold";
   - Replay Mode toggle.
5. **VR Lab (`/lab`):** choose a payoff and methods; "Race at equal cost" runs live with animated convergence lines and error bands; histogram of estimator spread across replications; efficiency table; an explanation card per method (intuition + formula + when it fails).
6. **Accuracy (`/accuracy`):** coverage, PIT and CRPS per model; the advisor's paper-trading record against hold; data freshness.
7. **Methodology (`/methodology`):** the math, references and limitations, written for a smart non-expert.
8. **Settings:** API key status (never display keys), default risk and budget, interval.

### 9.3 Interaction rules
- Live values flash green or red briefly when they change.
- Show "Market closed, showing the last session. Next open in 14h 22m" whenever the market is closed.
- Loading skeletons, never blank charts.
- Mobile responsive (single column under 768 px).

### 9.4 Accessibility and trust
- Contrast at least 4.5:1, keyboard navigation, and an `aria-label` on every chart.
- Every recommendation shows its inputs, the time stamp and the data delay (IEX real-time or 15-minute SIP).

### 9.5 Replay Mode (needed for development on weekends and for the demo)
Pick any past session and replay its 1-minute bars at 1x to 60x speed through the *same* pipeline (ingest, forecast, advisor), labelled "REPLAY: Dec 11, 2026" in a banner.

---

## 10. Testing strategy
- **Unit tests:** every analytic formula, every VR estimator (unbiasedness z-test), path generators (moments, martingale property), the env (constraints, budget cap, costs), DP vs FQI agreement.
- **Property tests (`hypothesis`):** random actions and states never break constraints; cumulative buys never exceed `B_max`.
- **Regression tests:** the efficiency table must not drop by more than 20% between commits (cached reference).
- **End-to-end:** replay a fixed session and snapshot the recommendations.

---

## 11. Risk register
| Risk | Mitigation |
|---|---|
| Deadline (Dec 16) | Track A first; cut 7b-10; keep experiments runnable within 4 h |
| Live data limits (30-symbol websocket, 200 calls/min) | stream only the active symbols; snapshot batching; caching |
| Overfitting the advisor to the simulator | evaluate only on held-out **real** days (E7); keep DP ground truth |
| Users over-trusting the advice | significance-gated HOLD default, CI shown, disclaimers, budget cap |
| Model mis-specification (fat tails, jumps, earnings) | ensemble, FHS, earnings-day flag and wider intervals |
| Data licensing when sharing | invite-only; check terms before wider access |

---

## 12. Commands
`make setup`, `make data` (download + clean), `make check-keys`, `make test`, `make exp` (E1 to E7), `make api`, `make web`, `make replay DATE=YYYY-MM-DD`, `make push MSG="..."` (secret check, commit and push), `make all` (reproduces every result for the paper).

## 13. Definition of done (Track A)
- `make all` reproduces every table and figure from a clean clone (`make data --from-scratch` rebuilds the data without the owner's folder, given Alpaca keys).
- Everything is pushed to GitHub, with a `phase-N` tag for each finished phase; before Dec 16, ask the owner whether to make the repo public for grading.
- Tests pass; the README explains the project, the setup and the results with figures.
- The minimal UI demo works in Replay Mode.
- `results/SUMMARY.md` exists for the paper.

## 14. Working rules for Claude Code
- Follow the phases in order and run the tests at the end of each phase.
- Keep `PROGRESS.md`: what is done, decisions made, open questions, next step. Update it after each phase.
- When something in this plan turns out wrong in practice (an API changed, a method underperforms), note it in `PROGRESS.md`, choose the most reasonable fix and continue; ask the owner only for keys, data paths or decisions that cannot be reversed.
- **Commit and push after every completed step** (each numbered step inside a phase), following Section 16. Never commit `.env`, keys or raw data.
- Prefer clarity over cleverness; type hints and docstrings on the public functions in `mc/`, `vr/` and `rl/`.

## 15. Key references (cite in the methodology page and the paper)
- Glasserman, *Monte Carlo Methods in Financial Engineering* (2003)
- Giles, "Multilevel Monte Carlo path simulation", *Operations Research* (2008)
- Owen, *Monte Carlo theory, methods and examples*; Dick, Kuo and Sloan, "High-dimensional integration: the quasi-Monte Carlo way" (2013)
- Glasserman, Heidelberger and Shahabuddin, importance sampling for option pricing (1999)
- Longstaff and Schwartz, "Valuing American options by simulation" (2001)
- Andersen, "Efficient simulation of the Heston stochastic volatility model" (2008); Fang and Oosterlee, COS method (2008)
- Almgren and Chriss, "Optimal execution of portfolio transactions" (2001); Avellaneda and Stoikov (2008)
- Corsi, HAR-RV (2009); Bollerslev, GARCH (1986)
- Gneiting and Raftery, proper scoring rules and CRPS (2007)
- Sutton and Barto (2018); Mnih et al., DQN (2015); Schulman et al., PPO (2017); Bertsekas, rollout algorithms
- Greensmith, Bartlett and Baxter, variance reduction for policy-gradient estimates (2004)

## 16. GitHub workflow (automatic, after every step)

### 16.1 Access and repo setup (first session)
- Check access with `gh auth status`. If it fails, ask the owner to run `gh auth login` once (GitHub.com, HTTPS, log in with the browser), then continue. Until access works, keep committing locally and push everything once it does.
- Create the repo if it does not exist: `gh repo create mc-lab --private --source=. --remote=origin --push`, with a description. It stays **private** until the owner approves making it public for grading (ask before Dec 16; making a repo public is the owner's decision).
- Default branch `main`. Add a short `README.md` on the first commit.

### 16.2 After every completed step
Run `make push MSG="<type>(<scope>): <what changed>"`, which calls `scripts/git_step.sh` and does, in order:
1. `ruff` and the fast tests (`pytest -m "not slow"`); if they fail, fix the problem first, never push broken code to `main`;
2. `python scripts/check_secrets.py`: abort if any staged file contains a value from `.env`, an Alpaca-style key, or a file larger than 5 MB (except `data/manifest.json`, which is small);
3. `git add -A && git commit -m "$MSG"`;
4. `git push origin main`; on failure, retry once, then log it in `PROGRESS.md` and continue (push on the next step).

Use conventional commit messages, for example `feat(vr): add scrambled Sobol with Brownian bridge`, `test(rl): property test for budget cap`, `data: download 1-minute bars for dev universe`.

### 16.3 After every completed phase
- Update `PROGRESS.md` and `README.md` (status table of phases), commit, push, then tag: `git tag phase-N && git push origin phase-N`.

### 16.4 What is committed
- Code, tests, config, `data/manifest.json`, `data/universe/*.csv`, `results/` (tables, small figures, `SUMMARY.md`), docs.
- Never: `.env`, `data/raw/`, `data/processed/`, `data/cache/`, model checkpoints larger than 5 MB (store them locally; document how to regenerate), `node_modules/`, `logs/`.
