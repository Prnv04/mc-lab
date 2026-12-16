"""Project configuration and paths."""

from __future__ import annotations

import csv
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """The parsed ``config/config.yaml``."""
    return yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))


def data_override() -> Path | None:
    """``MCLAB_DATA_DIR``: a separate data folder for the live app, so refreshing it never changes experiment data."""
    d = os.environ.get("MCLAB_DATA_DIR")
    return (ROOT / d).resolve() if d else None


def path(key: str) -> Path:
    """An absolute path from the ``paths`` section of the config (data paths follow ``MCLAB_DATA_DIR``)."""
    rel = load_config()["paths"][key]
    base = data_override()
    if base is not None and key in ("data_raw", "data_processed", "data_cache", "manifest"):
        return base / Path(rel).relative_to("data")
    return (ROOT / rel).resolve()


def report_dir() -> Path:
    """Where data-quality reports go: ``results/`` for the experiments, the data folder for the live app."""
    return path("data_cache") if data_override() else ROOT / "results"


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
