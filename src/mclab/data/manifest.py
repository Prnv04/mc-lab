"""Read and update ``data/manifest.json`` (committed; describes every dataset)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from mclab.config import path as config_path

ROOT = Path(__file__).resolve().parents[3]


def frame_checksum(df: pd.DataFrame) -> str:
    """Order-independent-of-file-layout checksum of a frame's values (sha256, 16 hex)."""
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def load() -> dict[str, Any]:
    f = config_path("manifest")
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {"datasets": {}}


def record(name: str, df: pd.DataFrame, path: Path, source: str, **extra: Any) -> dict[str, Any]:
    """Store one dataset's entry (source, symbols, date range, rows, checksum)."""
    man = load()
    entry: dict[str, Any] = {
        "source": source,
        "path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
        "rows": int(len(df)),
        "checksum": frame_checksum(df),
        "updated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    for col in ("date", "timestamp"):
        if col in df.columns and len(df):
            entry["start"] = str(pd.Timestamp(df[col].min()))
            entry["end"] = str(pd.Timestamp(df[col].max()))
            break
    if "symbol" in df.columns:
        entry["symbols"] = sorted(map(str, df["symbol"].unique()))
    entry.update(extra)
    man["datasets"][name] = entry
    f = config_path("manifest")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return entry
