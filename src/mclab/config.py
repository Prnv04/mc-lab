"""Project configuration and paths."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """The parsed ``config/config.yaml``."""
    return yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))


def path(key: str) -> Path:
    """An absolute path from the ``paths`` section of the config."""
    return (ROOT / load_config()["paths"][key]).resolve()


def universe(name: str = "dev") -> list[str]:
    """Symbols of a named universe: from the config, or the latest index snapshot (``sp100``, ``sp500``)."""
    cfg = load_config()["universe"]
    if name in cfg:
        return list(cfg[name])
    files = sorted(path("universe_dir").glob(f"{name}_*.csv"))
    if not files:
        raise KeyError(f"unknown universe {name!r}: not in the config and no snapshot in {path('universe_dir')}")
    with files[-1].open(encoding="utf-8", newline="") as f:
        return [row["symbol"] for row in csv.DictReader(f)]
