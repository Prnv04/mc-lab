"""Tests for the equal-cost efficiency harness."""

import math

from mclab.eval.efficiency import Efficiency, gain, measure
from mclab.vr import basic, qmc
from mclab.vr.problems import GBMProblem


def _e(var: float, t: float, rmse: float = 1.0) -> Efficiency:
    return Efficiency("m", "p", 100, 10, 0.0, var, t, 0.0, rmse, 0.0)


def test_gain_formula() -> None:
    assert gain(_e(4.0, 1.0), _e(1.0, 2.0)) == 2.0  # 4x less variance at 2x the time
    assert gain(_e(1.0, 1.0, rmse=2.0), _e(1.0, 1.0, rmse=1.0), use_mse=True) == 4.0
    assert math.isnan(gain(_e(0.0, 1.0), _e(1.0, 1.0)))


def test_measure_and_qmc_gain_on_asian() -> None:
    p = GBMProblem("asian", "asian_geo", 100.0, m=8)
    base = measure("plain", basic.plain_mc, p, 4096, 10, 0)
    q = measure("qmc", qmc.qmc, p, 4096, 10, 0)
    assert base.n_rep == 10 and base.var > 0 and base.time > 0
    assert q.var < base.var / 5


def test_all_e1_methods_run_at_small_n() -> None:
    """Every E1 method must accept a small budget (the harness warm-up uses at most 4096 paths)."""
    import importlib.util
    from pathlib import Path

    from mclab.vr.core import run

    spec = importlib.util.spec_from_file_location(
        "e1", Path(__file__).resolve().parents[1] / "experiments" / "e1_efficiency.py")
    e1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e1)
    p = GBMProblem("call_atm", "call", 100.0)
    for name, (fn, opts, only) in e1.METHODS.items():
        if only is None or "call_atm" in only:
            assert run(fn, p, 1024, 0, **opts).value > 0, name
