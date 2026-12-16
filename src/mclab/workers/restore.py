"""Put a nightly backup of the app database back: ``python -m mclab.workers.restore [NAME]``.

Without a name it lists the backups. Stop the API first. The database being replaced is
kept next to the backups as ``replaced-<time>.sqlite``.
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from contextlib import closing

from mclab.api import nyse
from mclab.config import path
from mclab.workers.refresh import db_file


def restore(name: str) -> None:
    src = path("data_cache") / "backups" / name
    if "/" in name or "\\" in name or not src.is_file():
        raise SystemExit(f"no backup named {name}")
    with closing(sqlite3.connect(src)) as c:
        if c.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise SystemExit(f"{name} is damaged; nothing was changed")
    dst = db_file()
    if dst.exists():
        keep = src.parent / f"replaced-{nyse.ny_now().strftime('%Y%m%d-%H%M%S')}.sqlite"
        with closing(sqlite3.connect(dst)) as a, closing(sqlite3.connect(keep)) as b:
            a.backup(b)  # includes writes still in the write-ahead log
    for tail in ("-wal", "-shm"):  # they belong to the old database
        dst.with_name(dst.name + tail).unlink(missing_ok=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?")
    a = ap.parse_args(argv)
    if a.name is None:
        for f in sorted((path("data_cache") / "backups").glob("*.sqlite")):
            print(f.name)
        return
    restore(a.name)
    print(f"restored {a.name}", file=sys.stderr)


if __name__ == "__main__":
    main()
