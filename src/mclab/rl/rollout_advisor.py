"""Rollout policy improvement with common random numbers: the live advisor.

For each feasible candidate trade ``u`` at the current state, the same simulated
paths are run forward: ``u`` now, then the base policy (DP or FQI) to the close.
``Q(s, u) - Q(s, 0)`` is estimated from paired differences on identical paths
(CRN). The paths are randomized QMC (scrambled Sobol) with antithetic pairs,
in ``n_rep`` independent randomizations that give a valid confidence interval,
and the realized P&L is replaced by its conditional mean (a martingale control
variate that leaves every policy's expected value unchanged).

Two comparisons decide (``gate="day"``, the live rule):

- step gain, ``Q(s, u) - Q(s, 0)``: trading ``u`` now against waiting one interval
  and then following the base policy. Its lower 90% bound must be above 0. This
  picks the trade.
- day gain, ``Q(s, u) - J_hold(s)``: the whole plan (``u`` now, then the base
  policy) against never trading again before the close. Its lower 90% bound must
  be above 0 and its estimate above ``min_gain`` dollars. This decides whether
  acting is worth it at all.

``gate="step"`` is the earlier rule, with ``min_gain`` applied to the step gain. A
plan made of several small trades rarely gains ``min_gain`` from any single one, so
that rule blocks most of it (E7 reports both). It is kept for Phase 4's results.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from scipy import stats

from mclab.mc.rng import sobol_normals
from mclab.rl.dp_solver import DPSolution
from mclab.rl.env import Policy, Spec, State, action_grid, feasible, project, simulate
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
    day_gain: np.ndarray | None = None  # estimated Q(s, u) - value of holding to the close
    day_lo: np.ndarray | None = None
    day_hi: np.ndarray | None = None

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


def choose(gain: np.ndarray, lo: np.ndarray, day_gain: np.ndarray, day_lo: np.ndarray, min_gain: float,
           gate: Literal["day", "step"] = "day") -> np.ndarray:
    """Index of the recommended candidate along the last axis; 0 is HOLD. Shared by the live advisor and E7."""
    good = (lo > 0) & ((gain > min_gain) if gate == "step" else (day_lo > 0) & (day_gain > min_gain))
    good[..., 0] = False
    return np.argmax(np.where(good, gain, -np.inf), axis=-1)  # no good trade: all -inf, so index 0


def hold_value(spec: Spec, day: Day, st: State) -> np.ndarray:
    """Exact objective of never trading again, zero drift: minus the risk charge, and in flat mode the closing trade."""
    if np.any(day.mu):
        raise ValueError("closed form for zero drift only")
    v = day.var[st.t:]
    growth = np.cumprod(np.concatenate([[1.0], 1.0 + v[:-1]]))  # E[S_k^2] / S_t^2
    out = -spec.lam * (st.q * st.S) ** 2 * (v * growth).sum()
    if spec.mode == "flat":  # the cost is linear in the price, and the price is a martingale
        u = project(replace(spec, cap=10**12), spec.target - st.q, st.q, st.b, st.S, day.volume[-1])
        out = out - spec.costs.cost(u, st.S, day.volume[-1])
    return out


def live_rule(dp: DPSolution, min_gain: float, gate: Literal["day", "step"] = "day") -> Policy:
    """The app's decision rule as a policy, on the exact DP values instead of simulated ones (zero drift)."""
    def pol(st: State, spec: Spec, day: Day) -> np.ndarray:
        Q = dp.q_values(st.t, st.S, st.q, st.b)
        gain, dgain = Q - Q[:, :1], Q - hold_value(spec, day, st)[:, None]
        return dp.actions[choose(gain, gain, dgain, dgain, min_gain, gate)]
    return pol


def _never(st: State, spec: Spec, day: Day) -> np.ndarray:
    return np.zeros_like(st.q)


def advise(spec: Spec, day: Day, st: State, base_policy: Policy, n_paths: int = 2048, n_rep: int = 8,
           level: float = 0.90, min_gain: float = 1.0, seed: int = 0, reward: str = "expected",
           gate: Literal["day", "step"] = "day") -> Advice:
    """Advice at a single state ``st`` (arrays of length 1)."""
    grid = action_grid(spec)
    ok = feasible(spec, grid, st.q, st.b, st.S, day.volume[st.t])[0]
    cands = grid[ok]
    A = len(cands)
    rem = day.n - st.t
    diffs = np.empty((n_rep, A))
    days = np.empty((n_rep, A))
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
        one = State(st.t, np.repeat(st.S, P), np.repeat(st.q, P), np.repeat(st.b, P), st.S_open, np.zeros(P))
        days[r] = vals - simulate(spec, day, _never, z, st=one, reward=reward)["reward"].mean()  # same paths
    gain = diffs.mean(axis=0)
    se = diffs.std(axis=0, ddof=1) / np.sqrt(n_rep)
    tq = stats.t.ppf(0.5 + level / 2, n_rep - 1)
    lo, hi = gain - tq * se, gain + tq * se
    day_gain = days.mean(axis=0)
    day_se = days.std(axis=0, ddof=1) / np.sqrt(n_rep)
    day_lo, day_hi = day_gain - tq * day_se, day_gain + tq * day_se
    i = int(choose(gain, lo, day_gain, day_lo, min_gain, gate))
    other = "holding to the close" if spec.mode == "hold" else "waiting for the final trade of the day"
    best = float(day_gain.max())
    if i:
        g, g_lo, g_hi = (gain, lo, hi) if gate == "step" else (day_gain, day_lo, day_hi)
        ci = ("simulation error < 0.01 USD" if g_hi[i] - g_lo[i] < 0.01
              else f"{int(level * 100)}% CI [{g_lo[i]:.2f}, {g_hi[i]:.2f}]")
        reason = (f"risk-adjusted gain {g[i]:.2f} USD over HOLD, {ci}" if gate == "step" else
                  f"trading now and following the plan is worth {g[i]:.2f} USD more than {other} "
                  f"(risk-adjusted, {ci})")
    elif gate == "step" or best < 0.01:
        reason = "no trade beats HOLD significantly" if gate == "step" else "no trade left today is worth its cost"
    elif best <= min_gain:
        reason = (f"trading for the rest of the day would be worth only {best:.2f} USD over {other}, "
                  f"below the {min_gain:.2f} USD minimum")
    else:
        reason = (f"waiting is the best move for this interval; the plan may trade later "
                  f"(worth {best:.2f} USD over {other})")
    return Advice(int(cands[i]), cands, gain, lo, hi, float(q0s.mean()), se, reason, day_gain, day_lo, day_hi)
