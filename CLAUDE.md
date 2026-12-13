# CLAUDE.md

This repo is **MonteCarlo Lab**: variance-reduced Monte Carlo simulation, plus a reinforcement-learning intraday trading advisor and a live web UI. The full build plan is in `PLAN.md`. **Read `PLAN.md` fully at the start of every session**, then read `PROGRESS.md` (if it exists) to see where work stopped.

## First session
1. Check GitHub access (`gh auth status`). If it is missing, ask the owner to run `gh auth login` once; meanwhile commit locally. Then create the private repo `mc-lab` and push (PLAN.md, Section 16.1).
2. Check `.env` for `ALPACA_API_KEY` and `ALPACA_SECRET_KEY`. If missing, show the owner the signup steps in PLAN.md Section 4.1 and keep working with the no-key fallbacks. **Do not try to create the Alpaca account yourself or fill in any signup form**; the owner does that.
3. Start Phase 0. The owner will share a folder from an earlier volatility project in this chat. **Inventory it first, reuse the data and code that fit the plan, and download only what is missing** (PLAN.md, Phase 0, step 2). If the folder has not been shared yet, ask for its path; build the repo skeleton and the download code in the meantime. Never modify the original folder, and never copy any keys found in it.

## Priorities
1. **Track A is due Dec 16, 2026** (ELEN E6885 final project): Phases 0 to 6 plus the minimal UI (7a). Finish it before any Track B work.
2. The project must stay **reinforcement-learning centred** (the RL advisor and variance reduction for RL). Monte Carlo variance reduction alone is not enough for the course.

## Git: commit and push after every step
- After each completed numbered step in a phase, run `make push MSG="type(scope): message"` (lint, fast tests, secret check, commit, push). After each phase: update `PROGRESS.md` and the README status table, push, and tag `phase-N`.
- Never push failing tests to `main`. If a push fails, retry once, log it in `PROGRESS.md` and carry on.
- Never commit `.env`, keys, `data/raw/`, `data/processed/`, `data/cache/`, logs or files over 5 MB.
- Keep the repo private; ask the owner before making it public.

## Hard rules
- **Never place trades or call any broker trading or order endpoint** (not even paper trading). Alpaca keys are used for market data only. The app only advises.
- **The max buy budget (USD) is a hard constraint.** The environment and the advisor must never suggest buys whose cumulative cost exceeds the user's `B_max`; enforce it by masking or projection and test it.
- Never invent results. Every reported number comes from `experiments/` scripts writing to `results/`.
- Report numerical (simulation) error and model error separately; never present forecasts as certain.
- Use fixed seeds; run experiments with 5 seeds and report mean +/- std.
- Use plain hyphens, never em-dashes, in all user-facing text (UI copy, README, docs).

## Workflow
- Work phase by phase; check each phase's acceptance criteria and run `make test` before moving on.
- Update `PROGRESS.md` after each phase (done, decisions, open questions, next step).
- Ask the owner only for GitHub access, API keys, or decisions that cannot be reversed (such as making the repo public). Otherwise pick the most reasonable option, record it in `PROGRESS.md` and keep going.
