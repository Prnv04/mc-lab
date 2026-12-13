"""High-precision reference values for problems without a closed form.

Arithmetic Asian call and discretely monitored down-and-out call under GBM:
randomized QMC (scrambled Sobol, Brownian bridge) plus control variates whose
coefficient comes from a separate pilot scrambling (no same-sample bias).
Results are cached in ``results/phase2/references.json`` with their standard
errors (from independent scramblings). Computed in chunks to keep memory low.

Usage: ``python -m mclab.vr.reference`` (re-computes and rewrites the cache).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np

from mclab.config import ROOT
from mclab.mc import rng

log = logging.getLogger(__name__)
CACHE = ROOT / "results" / "phase2" / "references.json"
N_SCRAMBLE, LOG2_N = 64, 16  # 64 scramblings x 65,536 paths = 4.2M paths


def _key(p: Any) -> str:
    return f"{p.kind}|K={p.K}|S0={p.S0}|r={p.r}|sigma={p.sigma}|T={p.T}|m={p.m}|H={p.H}|q={p.q}"


def _batch(p: Any, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Z = rng.sobol_normals(2**LOG2_N, p.dims, seed)
    S = p.paths(Z, "brownian_bridge")
    y = p.payoff(S)
    ctrl = p.controls(S, Z)
    X = np.column_stack([c[0] for c in ctrl.values()])
    mu = np.array([c[1] for c in ctrl.values()])
    return y, X, mu


def compute(p: Any, seed: int = 20261213) -> dict[str, float]:
    seeds = rng.np.random.SeedSequence(seed).spawn(N_SCRAMBLE + 1)
    s = [int(x.generate_state(1)[0]) for x in seeds]
    y0, X0, _ = _batch(p, s[0])  # pilot for the CV coefficients
    Xc = X0 - X0.mean(axis=0)
    beta = np.linalg.lstsq(Xc, y0 - y0.mean(), rcond=None)[0]
    ests = []
    for k in range(1, N_SCRAMBLE + 1):
        y, X, mu = _batch(p, s[k])
        ests.append(float(np.mean(y - (X - mu) @ beta)))
    ests_a = np.array(ests)
    return {"value": float(ests_a.mean()), "stderr": float(ests_a.std(ddof=1) / np.sqrt(len(ests_a))),
            "paths": N_SCRAMBLE * 2**LOG2_N, "method": "RQMC (Sobol + Brownian bridge) + pilot-beta control variates"}


def _load() -> dict[str, Any]:
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


def reference(p: Any) -> dict[str, float]:
    """Cached reference (value and stderr), computing it if missing."""
    cache = _load()
    k = _key(p)
    if k not in cache:
        log.info("computing reference for %s", k)
        cache[k] = compute(p)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")
    return cache[k]


def reference_value(p: Any) -> float:
    return float(reference(p)["value"])


def reference_stderr(p: Any) -> float:
    """Standard error of the reference (0 for closed forms)."""
    if getattr(p, "kind", None) in ("asian_arith", "barrier_do"):
        return float(reference(p)["stderr"])
    return 0.0


def main() -> None:
    from mclab.vr.problems import standard_problems

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if CACHE.exists():
        CACHE.unlink()
    for p in standard_problems():
        if getattr(p, "kind", None) in ("asian_arith", "barrier_do"):
            r = reference(p)
            log.info("%s: %.8f +/- %.2e", p.name, r["value"], r["stderr"])


if __name__ == "__main__":
    main()
