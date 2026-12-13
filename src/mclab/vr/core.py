"""Common types and the budget driver for variance-reduction methods.

A *method* is a function ``method(problem, n_paths, seed, **opts)`` returning
either

- an array of i.i.d. *units* whose mean is the estimate (plain MC payoffs,
  antithetic pair averages, control-variate-adjusted payoffs, or the estimates
  of independent sub-batches for QMC / stratified / moment matching), or
- a tuple ``(value, stderr)`` for methods with their own error formula (MLMC).

:func:`run` wraps one call into an :class:`Estimate` with the measured wall
time; :func:`run_budget` repeats calls until a draw or wall-clock budget is
used, which is the equal-cost mode of PLAN.md Phase 2.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SUB_BATCHES = 32  # independent replicates inside batch-level methods (RQMC scramblings etc.)


@dataclass
class Estimate:
    """Result of one estimator run."""

    value: float
    stderr: float
    n_used: int
    wall_time: float
    extra: dict[str, Any] = field(default_factory=dict)

    def z(self, exact: float) -> float:
        return (self.value - exact) / self.stderr if self.stderr > 0 else np.inf * np.sign(self.value - exact)


Method = Callable[..., "np.ndarray | tuple[float, float]"]


def _summarize(out: np.ndarray | tuple[float, float]) -> tuple[float, float, int]:
    if isinstance(out, tuple):
        return float(out[0]), float(out[1]), 1
    u = np.asarray(out, dtype=float)
    se = float(u.std(ddof=1) / np.sqrt(len(u))) if len(u) > 1 else np.nan
    return float(u.mean()), se, len(u)


def run(method: Method, problem: Any, n_paths: int, seed: int, **opts: Any) -> Estimate:
    """One timed call of ``method``."""
    t0 = time.perf_counter()
    out = method(problem, n_paths, seed, **opts)
    wall = time.perf_counter() - t0
    value, se, units = _summarize(out)
    return Estimate(value, se, n_paths, wall, {"units": units})


@dataclass
class Budget:
    """Either a number of paths (draw budget) or seconds of wall clock (default)."""

    seconds: float | None = 1.0
    n_paths: int | None = None


def run_budget(method: Method, problem: Any, budget: Budget, seed: int, batch: int = 2**14,
               **opts: Any) -> Estimate:
    """Repeat independent batches until the budget is used; combine by inverse-variance-free pooling.

    Batches have equal size, so the pooled value is the mean of batch values and
    the stderr is ``sqrt(mean of batch variances / n_batches)``.
    """
    seeds = np.random.SeedSequence(seed)
    vals, vars_, used = [], [], 0
    t0 = time.perf_counter()
    while True:
        s = int(seeds.spawn(1)[0].generate_state(1)[0])
        v, se, _ = _summarize(method(problem, batch, s, **opts))
        vals.append(v)
        vars_.append(se**2)
        used += batch
        elapsed = time.perf_counter() - t0
        if budget.n_paths is not None and used >= budget.n_paths:
            break
        if budget.n_paths is None and budget.seconds is not None and elapsed >= budget.seconds and len(vals) >= 2:
            break
    k = len(vals)
    return Estimate(float(np.mean(vals)), float(np.sqrt(np.mean(vars_) / k)), used, elapsed, {"batches": k})


def split_seeds(seed: int, k: int) -> list[int]:
    """``k`` independent integer seeds derived from ``seed``."""
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(k)]
