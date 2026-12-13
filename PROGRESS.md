# Progress

## Current state (2026-12-13)
- Phase 0 in progress.

## Done
- GitHub access confirmed (`gh` logged in). Private repo `mc-lab` created.
- Alpaca keys added by the owner to `.env`; `scripts/check_keys.py` confirms market-data access (read-only, IEX latest bar).
- Repo skeleton, config, secret check and commit/push helper.

## Decisions
- Python 3.12 in `.venv` (system Python is 3.12.0).
- The owner's shared data folder is `D:\Projects\Data` (`../Data` from this repo), used by the Volatility project. It is read-only for this project; reused datasets are copied into `data/raw/existing/`.
- `make` is not installed on this Windows machine; the Makefile targets work with GNU make from Git Bash, and every target is also a plain command (see README).

## Open questions
- None yet.

## Next step
- Phase 0 step 2: data inventory (`results/data_inventory.md`).

## Push log
