# MonteCarlo Lab commands (PLAN.md Section 12). Works with GNU make from Git Bash.
SHELL := bash
ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python
else
PY ?= .venv/bin/python
endif
export PYTHONPATH := src

.PHONY: setup data data-scratch check-keys test test-all lint push exp all api api-live replay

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

api:
	$(PY) -m mclab.api

api-live:
	MCLAB_MODE=live $(PY) -m mclab.api

replay:
	MCLAB_REPLAY=$(DATE) MCLAB_REPLAY_SPEED=$(or $(SPEED),10) $(PY) -m mclab.api

NODE ?= web/.node/node-v26.15.0-win-x64
web:
	cd web && PATH="$(CURDIR)/$(NODE):$$PATH" npx next dev -p 3000

web-build:
	cd web && PATH="$(CURDIR)/$(NODE):$$PATH" npx tsc --noEmit && PATH="$(CURDIR)/$(NODE):$$PATH" npx next build

push:
	bash scripts/git_step.sh "$(MSG)"
