"""Rollout policy improvement with common random numbers: the live advisor.

For each feasible candidate trade ``u`` at the current state, the same simulated
paths are run forward: ``u`` now, then the base policy (DP or FQI) to the close.
``Q(s, u) - Q(s, 0)`` is estimated from paired differences on identical paths
(CRN). The paths are randomized QMC (scrambled Sobol) with antithetic pairs,
in ``n_rep`` independent randomizations that give a valid confidence interval,
and the realized P&L is replaced by its conditional mean (a martingale control
variate that leaves every policy's expected value unchanged).

A trade is recommended only if its lower 90% confidence bound over HOLD is above
0 and its estimated gain is above ``min_gain`` dollars; otherwise the advice is
HOLD.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from mclab.mc.rng import sobol_normals
from mclab.rl.env import Policy, Spec, State, action_grid, feasible, simulate
from mclab.rl.market import Day


@dataclass
class Advice:
    u: int
    actions: np.ndarray
    gain: np.ndarray  # estimated Q(s, u) - Q(s, 0)
    lo: np.ndarray
    hi: np.ndarray
    q_hold: float
    numerical_se: np.ndarray
    reason: str

    def table(self) -> list[dict]:
        return [{"u": int(a), "gain": float(g), "lo": float(lo), "hi": float(hi), "se": float(s)}
                for a, g, lo, hi, s in zip(self.actions, self.gain, self.lo, self.hi, self.numerical_se, strict=True)]


def crn_normals(n_paths: int, n_dims: int, n_rep: int, seed: int) -> list[np.ndarray]:
    """``n_rep`` independent sets of scrambled-Sobol normals with antithetic pairs."""
    half = n_paths // (2 * n_rep)
    m = max(int(np.round(np.log2(max(half, 1)))), 0)
    out = []
    for r in range(n_rep):
        z = sobol_normals(2**m, n_dims, seed * 1000 + r)
        out.append(np.concatenate([z, -z], axis=0))
    return out


def advise(spec: Spec, day: Day, st: State, base_policy: Policy, n_paths: int = 2048, n_rep: int = 8,
           level: float = 0.90, min_gain: float = 1.0, seed: int = 0, reward: str = "expected") -> Advice:
    """Advice at a single state ``st`` (arrays of length 1)."""
    grid = action_grid(spec)
    ok = feasible(spec, grid, st.q, st.b, st.S, day.volume[st.t])[0]
    cands = grid[ok]
    A = len(cands)
    rem = day.n - st.t
    diffs = np.empty((n_rep, A))
    q0s = np.empty(n_rep)
    for r, z in enumerate(crn_normals(n_paths, rem, n_rep, seed)):
        P = z.shape[0]
        big = State(st.t, np.repeat(st.S, P * A), np.repeat(st.q, P * A), np.repeat(st.b, P * A), st.S_open,
                    np.zeros(P * A))
        first = np.repeat(cands, P)
        out = simulate(spec, day, base_policy, np.tile(z, (A, 1)), st=big, first_action=first, reward=reward)
        vals = out["reward"].reshape(A, P).mean(axis=1)
        diffs[r] = vals - vals[0]  # cands[0] is HOLD (grid sorted by |u|)
        q0s[r] = vals[0]
    gain = diffs.mean(axis=0)
    se = diffs.std(axis=0, ddof=1) / np.sqrt(n_rep)
    tq = stats.t.ppf(0.5 + level / 2, n_rep - 1)
    lo, hi = gain - tq * se, gain + tq * se
    good = (lo > 0) & (gain > min_gain)
    if good.any():
        i = int(np.argmax(np.where(good, gain, -np.inf)))
        ci = ("simulation error < 0.01 USD" if hi[i] - lo[i] < 0.01
              else f"{int(level * 100)}% CI [{lo[i]:.2f}, {hi[i]:.2f}]")
        reason = f"risk-adjusted gain {gain[i]:.2f} USD over HOLD, {ci}"
    else:
        i = 0
        reason = "no trade beats HOLD significantly"
    return Advice(int(cands[i]), cands, gain, lo, hi, float(q0s.mean()), se, reason)
