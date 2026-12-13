"""Abort a commit if staged files contain secrets or are too large.

Checks every staged file for: any non-empty value from ``.env``, Alpaca-style
key patterns, and a size above 5 MB (``data/manifest.json`` is exempt).
Exits 1 and names the file (never the secret) on failure.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 5 * 1024 * 1024
SIZE_EXEMPT = {"data/manifest.json"}
FORBIDDEN_PATHS = (".env", "data/raw/", "data/processed/", "data/cache/", "logs/")
KEY_PATTERNS = [
    re.compile(rb"\b(PK|AK|CK)[A-Z0-9]{16,30}\b"),  # Alpaca key ids
    re.compile(rb"APCA-API-SECRET-KEY\s*[:=]\s*['\"]?[A-Za-z0-9/+]{30,}"),
]


def env_values() -> list[bytes]:
    path = ROOT / ".env"
    values: list[bytes] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                v = line.split("=", 1)[1].strip().strip('"').strip("'")
                if len(v) >= 8:
                    values.append(v.encode())
    return values


def staged_files() -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return [p for p in out.splitlines() if p]


def main() -> int:
    secrets = env_values()
    problems: list[str] = []
    for rel in staged_files():
        norm = rel.replace("\\", "/")
        is_env = norm == ".env" or (norm.startswith(".env.") and norm != ".env.example")
        if is_env or norm.startswith(FORBIDDEN_PATHS[1:]):
            problems.append(f"{rel}: path must never be committed")
            continue
        path = ROOT / rel
        if not path.is_file():
            continue
        if path.stat().st_size > MAX_BYTES and norm not in SIZE_EXEMPT:
            problems.append(f"{rel}: larger than 5 MB")
            continue
        data = path.read_bytes()
        if any(s in data for s in secrets):
            problems.append(f"{rel}: contains a value from .env")
        elif norm != "scripts/check_secrets.py" and any(p.search(data) for p in KEY_PATTERNS):
            problems.append(f"{rel}: looks like it contains an API key")
    if problems:
        print("secret check FAILED:")
        for p in problems:
            print("  " + p)
        return 1
    print("secret check OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
