# MonteCarlo Lab commands (PLAN.md Section 12). Works with GNU make from Git Bash.
SHELL := bash
ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python
else
PY ?= .venv/bin/python
endif
export PYTHONPATH := src

.PHONY: setup data data-scratch check-keys test test-fast lint push exp figures all api api-live replay web web-build

setup:
	python -m venv .venv
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m mclab.data.audit
	$(PY) -m mclab.data.download --universe dev --what daily,intraday,vix,rates,options,earnings,constituents
	$(PY) -m mclab.data.clean
	$(PY) -m mclab.data.card

data-scratch:
	$(PY) -m mclab.data.download --universe dev --what daily,intraday,vix,rates,options,earnings,constituents --from-scratch
	$(PY) -m mclab.data.clean
	$(PY) -m mclab.data.card

check-keys:
	$(PY) scripts/check_keys.py

lint:
	$(PY) -m ruff check src tests scripts experiments

test:
	$(PY) -m pytest -q

test-fast:
	$(PY) -m pytest -q -m "not slow"

# E1 to E7 (many hours); one at a time, because E1 to E3 measure run time
exp:
	for e in e1_efficiency e2_convergence e3_combinations e4_accuracy e5_policy_eval e6_pg_training e7_backtest; do \
	  $(PY) experiments/$$e.py || exit 1; done
	$(PY) experiments/e7_backtest.py --live-check

figures:
	$(PY) experiments/make_summary.py
	$(PY) experiments/make_paper_figures.py

# everything the paper reports, from the raw data on
all:
	$(MAKE) data
	$(MAKE) exp
	$(MAKE) figures

api:
	$(PY) -m mclab.api

api-live:
	MCLAB_MODE=live MCLAB_DATA_DIR=data/live $(PY) -m mclab.api

replay:
	MCLAB_REPLAY=$(DATE) MCLAB_REPLAY_SPEED=$(or $(SPEED),10) $(PY) -m mclab.api

NODE ?= web/.node/node-v26.15.0-win-x64
web:
	cd web && PATH="$(CURDIR)/$(NODE):$$PATH" npx next dev -p 3000

web-build:
	cd web && PATH="$(CURDIR)/$(NODE):$$PATH" npx tsc --noEmit && PATH="$(CURDIR)/$(NODE):$$PATH" npx next build

push:
	bash scripts/git_step.sh "$(MSG)"
