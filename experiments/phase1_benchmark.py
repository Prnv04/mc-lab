"""Phase 1 performance benchmark: 100,000 paths x 78 steps per path generator.

Writes ``results/phase1/benchmark.json`` (best and median of 5 timed runs after
a warm-up, in seconds, including normal generation). Usage:
``python experiments/phase1_benchmark.py``
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from mclab.mc import paths, rng
from mclab.models.intraday_seasonality import flat_weights

N, M, RUNS = 100_000, 78, 5
OUT = Path(__file__).resolve().parents[1] / "results" / "phase1" / "benchmark.json"


def timed(fn) -> dict[str, float]:
    fn()
    ts = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return {"best_s": round(min(ts), 4), "median_s": round(float(np.median(ts)), 4)}


def main() -> None:
    heston = paths.HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7)
    garch = paths.GarchParams(mu=0.0, omega=2e-6, alpha=0.08, beta=0.9, dist="t", nu=6.0)
    cases = {
        "gbm_standard": lambda: paths.gbm_paths(100.0, 0.0, 0.2, rng.pseudo_normals(N, M, 0), 1 / 252, M),
        "gbm_brownian_bridge": lambda: paths.gbm_paths(100.0, 0.0, 0.2, rng.pseudo_normals(N, M, 0), 1 / 252, M,
                                                       construction="brownian_bridge"),
        "gbm_pca": lambda: paths.gbm_paths(100.0, 0.0, 0.2, rng.pseudo_normals(N, M, 0), 1 / 252, M,
                                           construction="pca"),
        "gbm_sobol_brownian_bridge": lambda: paths.gbm_paths(100.0, 0.0, 0.2, rng.sobol_normals(2**17, M, 0),
                                                             1 / 252, M, construction="brownian_bridge"),
        "intraday": lambda: paths.intraday_paths(500.0, 0.01, flat_weights(), rng.pseudo_normals(N, M, 0), 0, 5),
        "heston_qe": lambda: paths.heston_paths(100.0, 0.0, heston, rng.pseudo_normals(N, 2 * M, 0), 1 / 252, M),
        "garch_t": lambda: paths.garch_paths(100.0, garch, 1e-4, rng.pseudo_normals(N, M, 0)),
    }
    res = {name: timed(fn) for name, fn in cases.items()}
    out = {
        "paths": N, "steps": M, "runs": RUNS, "target_s": 0.5,
        "note": "gbm_sobol_brownian_bridge uses 2**17 = 131,072 paths; timings include normal generation",
        "machine": {"platform": platform.platform(), "cpus": os.cpu_count()},
        "results": res,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    for k, v in res.items():
        print(f"{k:28s} best {v['best_s']:.3f}s  median {v['median_s']:.3f}s")


if __name__ == "__main__":
    main()
