#!/usr/bin/env bash
# Lint, fast tests, secret check, commit and push (PLAN.md Section 16.2).
# Usage: scripts/git_step.sh "type(scope): message"
set -euo pipefail
cd "$(dirname "$0")/.."

MSG="${1:?commit message required}"
PY="${PYTHON:-.venv/Scripts/python}"
[ -x "$PY" ] || PY=".venv/bin/python"

"$PY" -m ruff check src tests scripts experiments
"$PY" -m pytest -q -m "not slow"

git add -A
"$PY" scripts/check_secrets.py || { git reset -q; exit 1; }

if git diff --cached --quiet; then
  echo "nothing to commit"
else
  git commit -q -m "$MSG" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
fi

if ! git push -q origin main; then
  echo "push failed, retrying once"
  if ! git push -q origin main; then
    echo "- $(date -u +%Y-%m-%dT%H:%MZ) push failed for: $MSG (will push on next step)" >> PROGRESS.md
    echo "push failed twice; logged in PROGRESS.md"
  fi
fi
