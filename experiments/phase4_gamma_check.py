"""Check the calibrated risk-aversion presets: end-of-day P&L variance of the DP policy vs holding.

Reads the presets from ``results/phase4/acceptance.json`` and writes
``results/phase4/gamma_check.json``. Usage: python experiments/phase4_gamma_check.py
"""

from __future__ import annotations

import json

import numpy as np
from phase4_advisor import OUT, make

from mclab.rl import baselines, dp_solver
from mclab.rl.env import simulate


def main() -> None:
    presets = json.loads((OUT / "acceptance.json").read_text())["gamma"]
    z = np.random.default_rng(2024).standard_normal((2**14, 78))
    out = {}
    for name, g in presets.items():
        spec, day = make(g, 0.0)
        sol = dp_solver.solve(spec, day)
        dp = simulate(spec, day, sol.policy, z)["pnl"]
        hold = simulate(spec, day, baselines.hold, z)["pnl"]
        out[name] = {"gamma": g, "var_ratio_vs_hold": float(dp.var() / hold.var())}
        print(name, out[name], flush=True)
    (OUT / "gamma_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
