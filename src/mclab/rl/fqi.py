"""Fitted Q-iteration / least-squares Monte Carlo (approximate DP).

For each interval ``t`` (backwards) the continuation value of the post-decision
state ``(q', b', x)`` is regressed on a polynomial basis:

    C_t(q', b', x) ~ E[ V_{t+1}(q', b', x_{t+1}) | x_t = x ],
    Q_t(s, u) = q' S mu_t - cost(u) - lam q'^2 S^2 var_t + C_t(q', b', x).

Targets come from simulated one-step transitions (antithetic pairs, averaged),
with ``V_{t+1}`` evaluated through the already fitted ``C_{t+1}``. Unlike the
grid DP, nothing here depends on a state grid, so it scales to more state
variables.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations_with_replacement

import numpy as np

from mclab.mc.rng import generator
from mclab.rl.dp_solver import greedy
from mclab.rl.env import Spec, State, action_grid, project
from mclab.rl.market import Day


def poly_features(X: np.ndarray, degree: int) -> np.ndarray:
    """All monomials of the columns of ``X`` up to ``degree`` (with the constant)."""
    cols = [np.ones(X.shape[0])]
    for d in range(1, degree + 1):
        for idx in combinations_with_replacement(range(X.shape[1]), d):
            cols.append(np.prod(X[:, idx], axis=1))
    return np.stack(cols, axis=1)


@dataclass
class FQISolution:
    spec: Spec
    day: Day
    actions: np.ndarray
    beta: np.ndarray  # (n, n_features)
    degree: int
    q_scale: float
    r2: np.ndarray
    budget_hinges: tuple[float, ...] = ()

    def _features(self, q: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
        sp = self.spec
        bn = b / sp.B_max if sp.B_max > 0 else np.zeros_like(b)
        qn, xn = q / self.q_scale, x / self.day.sigma_day
        F = poly_features(np.stack([qn, bn, xn], axis=1), self.degree)
        if not self.budget_hinges:
            return F
        # piecewise-linear terms in the budget follow the kink where the budget runs out
        H = [np.maximum(bn - k, 0.0) for k in self.budget_hinges]
        extra = [h * m for h in H for m in (np.ones_like(qn), qn, xn, qn * qn)]
        return np.concatenate([F, np.stack(extra, axis=1)], axis=1)

    def continuation(self, t: int, q: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
        if t >= self.day.n:
            return np.zeros(len(q))
        return self._features(q, b, x) @ self.beta[t]

    def q_values(self, t: int, S: np.ndarray, q: np.ndarray, b: np.ndarray) -> np.ndarray:
        return _q_values(self, t, np.asarray(S, float), np.asarray(q, np.int64), np.asarray(b, float))

    def policy(self, st: State, spec: Spec, day: Day) -> np.ndarray:
        return self.actions[greedy(self.q_values(st.t, st.S, st.q, st.b), self.actions)]


def _immediate(spec: Spec, day: Day, t: int, S: np.ndarray, q: np.ndarray, b: np.ndarray, actions: np.ndarray):
    """Expected one-step reward, post-decision inventory and budget, feasibility; all ``(P, A)``."""
    V = day.volume[t]
    U = np.broadcast_to(actions[None, :], (len(S), len(actions)))
    Sm = S[:, None]
    c = spec.costs.cost(U, Sm, V)
    spend = spec.costs.spend(U, Sm, V)
    qn = q[:, None] + U
    bn = b[:, None] - spend
    if spec.recycle:
        bn = np.minimum(bn + spec.costs.proceeds(U, Sm, V), spec.B_max)
    ok = spend <= b[:, None]
    if not spec.allow_short:
        ok &= qn >= 0
    imm = qn * Sm * day.mu[t] - c - spec.lam * qn.astype(float) ** 2 * Sm**2 * day.var[t]
    return imm, qn, bn, ok


def _q_values(sol: FQISolution, t: int, S: np.ndarray, q: np.ndarray, b: np.ndarray) -> np.ndarray:
    imm, qn, bn, ok = _immediate(sol.spec, sol.day, t, S, q, b, sol.actions)
    x = np.broadcast_to(np.log(S / sol.day.S0)[:, None], qn.shape)
    cont = sol.continuation(t, qn.ravel(), bn.ravel(), x.ravel()).reshape(qn.shape)
    return np.where(ok, imm + cont, -1e300)


def _terminal(spec: Spec, day: Day, q: np.ndarray, b: np.ndarray, S: np.ndarray) -> np.ndarray:
    if spec.mode == "hold":
        return np.zeros(len(q))
    uT = project(replace(spec, cap=10**12), spec.target - q, q, b, S, day.volume[-1])
    return -spec.costs.cost(uT, S, day.volume[-1])


def solve(spec: Spec, day: Day, n_samples: int = 20000, degree: int = 3, x_span: float = 4.0,
          seed: int = 0, budget_hinges: tuple[float, ...] = ()) -> FQISolution:
    """Backward fitted Q-iteration with antithetic transition pairs."""
    rng = generator(seed)
    sd = day.sigma_day
    S_min = day.S0 * np.exp(-x_span * sd)
    q_hi = spec.q0 + int(spec.B_max / S_min) + 1
    q_lo = -q_hi if spec.allow_short else 0
    actions = action_grid(spec)
    q_scale = spec.q0 + spec.B_max / day.S0 + 1.0
    n_feat = poly_features(np.zeros((1, 3)), degree).shape[1] + 4 * len(budget_hinges)
    sol = FQISolution(spec, day, actions, np.zeros((day.n, n_feat)), degree, q_scale, np.zeros(day.n),
                      tuple(budget_hinges))
    for t in range(day.n - 1, -1, -1):
        q = rng.integers(q_lo, q_hi + 1, n_samples)
        b = rng.uniform(0, spec.B_max, n_samples) if spec.B_max > 0 else np.zeros(n_samples)
        x = rng.uniform(-x_span * sd, x_span * sd, n_samples)
        z = rng.standard_normal(n_samples)
        y = np.zeros(n_samples)
        for sgn in (1.0, -1.0):
            g = np.maximum(1.0 + day.mu[t] + np.sqrt(day.var[t]) * sgn * z, 1e-6)
            x1 = x + np.log(g)
            S1 = day.S0 * np.exp(x1)
            if t + 1 == day.n:
                y += 0.5 * _terminal(spec, day, q, b, S1)
            else:
                y += 0.5 * sol.q_values(t + 1, S1, q, b).max(axis=1)
        F = sol._features(q, b, x)
        beta, *_ = np.linalg.lstsq(F, y, rcond=None)
        sol.beta[t] = beta
        resid = y - F @ beta
        sol.r2[t] = 1.0 - resid.var() / max(y.var(), 1e-300)
    return sol
