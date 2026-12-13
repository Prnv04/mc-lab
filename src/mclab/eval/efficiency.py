"""Equal-cost efficiency of variance-reduction methods.

For a method and a problem, ``n_rep`` independent replications give the
variance of the estimator ``Var`` and the mean wall time ``t``. The efficiency
gain over plain Monte Carlo is

    gain = (Var_MC * t_MC) / (Var_VR * t_VR),

i.e. how many times less compute the method needs for the same standard
error. The RMSE against the exact value (bias included) is also recorded, and
an RMSE-based gain ``(MSE_MC t_MC) / (MSE_VR t_VR)`` covers biased methods
(MLMC, moment matching, LSMC).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from mclab.vr.core import Method, run, split_seeds


@dataclass
class Efficiency:
    method: str
    problem: str
    n_paths: int
    n_rep: int
    mean: float
    var: float
    time: float
    bias: float
    rmse: float
    mean_stderr: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def measure(name: str, method: Method, problem: Any, n_paths: int, n_rep: int, seed: int,
            exact: float | None = None, **opts: Any) -> Efficiency:
    """Variance, mean time, bias and RMSE over ``n_rep`` independent replications."""
    exact = problem.exact if exact is None else exact
    run(method, problem, min(n_paths, 1024), seed + 7919, **opts)  # untimed warm-up (JIT, caches, imports)
    ests = [run(method, problem, n_paths, s, **opts) for s in split_seeds(seed, n_rep)]
    vals = np.array([e.value for e in ests])
    times = np.array([e.wall_time for e in ests])
    ses = np.array([e.stderr for e in ests])
    err = vals - exact
    return Efficiency(name, getattr(problem, "name", "?"), n_paths, n_rep, float(vals.mean()),
                      float(vals.var(ddof=1)), float(times.mean()), float(err.mean()),
                      float(np.sqrt(np.mean(err**2))), float(np.nanmean(ses)))


def gain(base: Efficiency, other: Efficiency, use_mse: bool = False) -> float:
    """Work-normalized efficiency gain of ``other`` over ``base`` (nan if undefined)."""
    vb = base.rmse**2 if use_mse else base.var
    vo = other.rmse**2 if use_mse else other.var
    if vb <= 0 or vo <= 0 or other.time <= 0:
        return float("nan")
    return float(vb * base.time / (vo * other.time))
