"""Half days (13:00 close) against normal days: how much variance and which intraday shape (Phase 8).

Every stored half day of the development tickers is compared with the previous 20 full
sessions. The share sets ``advisor.half_day_variance_share`` in the config. The sample is
small (a handful of days), so the spread across days is reported next to the mean.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from mclab.config import ROOT, path, universe
from mclab.models.panel import rv_from_bars


def main() -> None:
    rows = []
    for sym in universe("dev"):
        b = pd.read_parquet(path("data_processed") / "bars_1min" / f"symbol={sym}.parquet",
                            columns=["session", "minute", "open", "close", "volume"])
        n = b.groupby("session").size()
        rv = rv_from_bars(b)["rv"]
        vol = b.groupby("session")["volume"].sum()
        full = n.index[n == 390]
        for d in n.index[n == 210]:
            prev = full[full < d][-20:]
            if len(prev) < 20:
                continue
            g = b[b["session"] == d]
            r2 = np.diff(np.log(np.r_[g["open"].iloc[0], g["close"].to_numpy()])) ** 2
            rows.append({"symbol": sym, "date": str(d.date()), "rv_share": rv[d] / rv[prev].mean(),
                         "volume_share": vol[d] / vol[prev].mean(), "first_half_share": r2[:105].sum() / r2.sum()})
    t = pd.DataFrame(rows)
    day = t.groupby("date")[["rv_share", "volume_share", "first_half_share"]].mean()
    out = {"n_days": len(day), "n_rows": len(t), "by_day": day.round(4).reset_index().to_dict(orient="records"),
           "mean": day.mean().round(4).to_dict(), "std_across_days": day.std(ddof=1).round(4).to_dict(),
           "time_share": round(210 / 390, 4)}
    f = ROOT / "results" / "phase8" / "half_days.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
