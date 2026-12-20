"""Exact dynamic programming on a grid: the ground-truth policy.

State grid: inventory ``q`` (every integer share in range, or every ``spec.lot``-th
share for very large positions, so ``q + u`` stays on the grid), remaining budget ``b`` (a coarse grid with linear interpolation) and
the log price ``x = log(S / S_open)`` (a uniform grid, linear interpolation).
The one-step expectation uses Gauss-Hermite quadrature on the normal innovation
(the variance-reduced expectation PLAN.md asks for). The market is the GBM /
intraday-seasonality model of ``market.Day`` with normal innovations and a known
drift path ``mu_t`` (0 without a validated signal).

Ties are broken toward the smallest trade, so HOLD wins whenever it is optimal.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numba import njit, prange
from numpy.polynomial.hermite_e import hermegauss

from mclab.rl.env import Spec, State, action_grid, project
from mclab.rl.market import Day

NEG = -1e300


@njit(cache=False, inline="always")
def _lin(grid0: float, step: float, n: int, v: float) -> tuple[int, float]:
    if n == 1:
        return 0, 0.0
    pos = (v - grid0) / step
    if pos <= 0.0:
        return 0, 0.0
    if pos >= n - 1:
        return n - 2, 1.0
    i = int(pos)
    return i, pos - i


@njit(cache=False)
def _interp(Vq: np.ndarray, b0: float, bstep: float, x0: float, xstep: float, b: float, x: float) -> float:
    nb, nx = Vq.shape
    ix, wx = _lin(x0, xstep, nx, x)
    if nb == 1:
        return (1.0 - wx) * Vq[0, ix] + wx * Vq[0, ix + 1]
    ib, wb = _lin(b0, bstep, nb, b)
    return ((1.0 - wb) * ((1.0 - wx) * Vq[ib, ix] + wx * Vq[ib, ix + 1])
            + wb * ((1.0 - wx) * Vq[ib + 1, ix] + wx * Vq[ib + 1, ix + 1]))


@njit(parallel=True, cache=False)
def _qvals(S, q, b, x, Vn, q_lo, lot, b0, bstep, x0, xstep, var_t, mu_t, vol_t, actions, hs, eta, fee, lam,
           allow_short, recycle, B_max, nodes, weights):  # pragma: no cover - numba
    P = S.shape[0]
    A = actions.shape[0]
    J = nodes.shape[0]
    nq = Vn.shape[0]
    sd = np.sqrt(var_t)
    out = np.empty((P, A))
    for i in prange(P):
        for a in range(A):
            u = actions[a]
            qn = q[i] + u
            if (not allow_short) and qn < 0:
                out[i, a] = NEG
                continue
            au = abs(u)
            c = au * (S[i] * (hs + eta * au / vol_t) + fee)
            spend = u * S[i] + c if u > 0 else 0.0
            if spend > b[i]:
                out[i, a] = NEG
                continue
            bn = b[i] - spend
            if recycle and u < 0:
                bn = min(bn + au * S[i] - c, B_max)
            qi = min(max((qn - q_lo) // lot, 0), nq - 1)
            cont = 0.0
            for j in range(J):
                g = max(1.0 + mu_t + sd * nodes[j], 1e-6)
                cont += weights[j] * _interp(Vn[qi], b0, bstep, x0, xstep, bn, x[i] + np.log(g))
            out[i, a] = qn * S[i] * mu_t - c - lam * qn * qn * S[i] * S[i] * var_t + cont
    return out


def greedy(Q: np.ndarray, actions: np.ndarray, rtol: float = 1e-10) -> np.ndarray:
    """Index of the best action, preferring the first (smallest ``|u|``) among near-ties."""
    mx = Q.max(axis=1, keepdims=True)
    return np.argmax(Q >= mx - rtol * (1.0 + np.abs(mx)), axis=1)


@dataclass
class DPSolution:
    spec: Spec
    day: Day
    actions: np.ndarray
    q_grid: np.ndarray
    b_grid: np.ndarray
    x_grid: np.ndarray
    V: np.ndarray  # (n + 1, nq, nb, nx)
    nodes: np.ndarray
    weights: np.ndarray

    def q_values(self, t: int, S: np.ndarray, q: np.ndarray, b: np.ndarray) -> np.ndarray:
        """``Q_t(s, u)`` for a batch of states, shape ``(P, A)``; infeasible actions get ``-1e300``."""
        sp, d = self.spec, self.day
        bstep = self.b_grid[1] - self.b_grid[0] if len(self.b_grid) > 1 else 1.0
        S = np.asarray(S, dtype=float)
        return _qvals(S, np.asarray(q, dtype=np.int64), np.asarray(b, dtype=float), np.log(S / d.S0), self.V[t + 1],
                      int(self.q_grid[0]), sp.lot, float(self.b_grid[0]), float(bstep), float(self.x_grid[0]),
                      float(self.x_grid[1] - self.x_grid[0]), float(d.var[t]), float(d.mu[t]), float(d.volume[t]),
                      self.actions, sp.costs.half_spread, sp.costs.eta, sp.costs.fee, sp.lam, sp.allow_short,
                      sp.recycle, float(sp.B_max), self.nodes, self.weights)

    def policy(self, st: State, spec: Spec, day: Day) -> np.ndarray:
        """The greedy DP action at the batch state ``st``."""
        Q = self.q_values(st.t, st.S, st.q, st.b)
        return self.actions[greedy(Q, self.actions)]

    def value(self, t: int, S: float, q: int, b: float) -> float:
        """``V_t(s)`` by one more Bellman step from the grid (exact at grid points)."""
        return float(self.q_values(t, np.array([S]), np.array([q]), np.array([b])).max())


def terminal_values(spec: Spec, day: Day, q_grid: np.ndarray, b_grid: np.ndarray, x_grid: np.ndarray) -> np.ndarray:
    """``V_n``: 0 in hold mode; minus the cost of the forced trade to the target in flat mode."""
    Q, B, X = np.meshgrid(q_grid, b_grid, x_grid, indexing="ij")
    if spec.mode == "hold":
        return np.zeros(Q.shape)
    S = day.S0 * np.exp(X)
    V = day.volume[-1]
    uT = project(replace(spec, cap=10**12), spec.target - Q.ravel(), Q.ravel(), B.ravel(), S.ravel(), V)
    return -spec.costs.cost(uT, S.ravel(), V).reshape(Q.shape)


def solve(spec: Spec, day: Day, nb: int = 11, nx: int = 31, x_span: float = 4.0, n_nodes: int = 9,
          q_max: int = 4000) -> DPSolution:
    """Backward induction over all ``day.n`` intervals."""
    if np.isfinite(day.nu):
        raise ValueError("the DP solver assumes normal innovations")
    sd = day.sigma_day
    x_grid = np.linspace(-x_span * sd, x_span * sd, nx)
    S_min = day.S0 * np.exp(x_grid[0])
    q_hi = spec.q0 + int(spec.B_max / S_min) + 1
    q_lo = -q_hi if spec.allow_short else 0
    if (q_hi - q_lo) // spec.lot > q_max:
        raise ValueError(f"inventory grid too large ({(q_hi - q_lo) // spec.lot} levels)")
    # trades are whole lots, so holdings keep the remainder of q0
    q_grid = np.arange(q_lo + (spec.q0 - q_lo) % spec.lot, q_hi + 1, spec.lot)
    b_grid = np.linspace(0.0, spec.B_max, nb) if spec.B_max > 0 else np.zeros(1)
    actions = action_grid(spec)
    nodes, w = hermegauss(n_nodes)
    w = w / w.sum()
    V = np.empty((day.n + 1, len(q_grid), len(b_grid), nx))
    V[day.n] = terminal_values(spec, day, q_grid, b_grid, x_grid)
    sol = DPSolution(spec, day, actions, q_grid, b_grid, x_grid, V, nodes, w)
    Qg, Bg, Xg = (a.ravel() for a in np.meshgrid(q_grid, b_grid, x_grid, indexing="ij"))
    Sg = day.S0 * np.exp(Xg)
    for t in range(day.n - 1, -1, -1):
        V[t] = sol.q_values(t, Sg, Qg, Bg).max(axis=1).reshape(V[t].shape)
    return sol


def policy_table(sol: DPSolution, t: int) -> np.ndarray:
    """Greedy actions on the full grid at interval ``t``, shape ``(nq, nb, nx)``."""
    Qg, Bg, Xg = (a.ravel() for a in np.meshgrid(sol.q_grid, sol.b_grid, sol.x_grid, indexing="ij"))
    Q = sol.q_values(t, sol.day.S0 * np.exp(Xg), Qg, Bg)
    return sol.actions[greedy(Q, sol.actions)].reshape(len(sol.q_grid), len(sol.b_grid), len(sol.x_grid))
