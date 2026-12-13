"""Smoke tests for the repo skeleton."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_package_imports() -> None:
    import mclab  # noqa: F401


def test_config_has_dev_universe() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
    assert cfg["universe"]["dev"] == ["SPY", "AAPL", "MSFT", "NVDA", "AMZN", "JPM"]


def test_gitignore_protects_secrets_and_data() -> None:
    text = (ROOT / ".gitignore").read_text()
    for entry in [".env", "data/raw/", "data/processed/", "data/cache/", "logs/"]:
        assert entry in text
