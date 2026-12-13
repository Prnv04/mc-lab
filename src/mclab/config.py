"""Project configuration and paths."""

from __future__ import annotations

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
    """Symbols of a named universe defined in the config."""
    return list(load_config()["universe"][name])
