"""The intraday inventory MDP: a vectorized core and a gymnasium wrapper.

State: interval ``t``, mid price ``S``, inventory ``q`` (integer shares) and the
remaining buy budget ``b`` (USD). Action: shares to trade, ``u > 0`` buy.

Hard constraints are enforced by projection inside ``step`` (never only by a
penalty), so no policy, learned or not, can break them:

- budget: a buy's spend (price plus costs) is at most ``b``; ``b`` then drops by
  the spend. Sales do not refill it unless ``recycle`` is set, so the cumulative
  suggested buying never exceeds ``B_max``;
- ``|u| <= cap`` shares per decision, integer shares;
- no shorting unless allowed: ``q + u >= 0``.

Reward (mean-variance, Almgren-Chriss style):
``r_t = q_{t+1} (S_{t+1} - S_t) - cost(u_t) - lam * q_{t+1}^2 * S_t^2 * var_t``.
``reward="expected"`` replaces the realized P&L term by its conditional mean
``q_{t+1} S_t mu_t``. The difference is a martingale increment with mean zero
under every policy, so the expected return of every policy is unchanged; it is a
control variate on the reward (used for training and policy evaluation).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import gymnasium as gym
import numpy as np

from mclab.rl.costs import CostModel
from mclab.rl.market import Day, innovations


@dataclass(frozen=True)
class Spec:
    """The user's settings for one holding."""

    q0: int
    B_max: float
    cap: int
    lam: float
    costs: CostModel = field(default_factory=CostModel)
    mode: Literal["hold", "flat"] = "hold"
    target: int = 0
    allow_short: bool = False
    recycle: bool = False
    n_levels: int = 21
    lot: int = 1  # trades are multiples of this; above 1 only for positions too large for a share-by-share grid

    def __post_init__(self) -> None:
        if self.B_max < 0 or self.q0 < 0 and not self.allow_short or self.cap < 1 or not 1 <= self.lot <= self.cap:
            raise ValueError("invalid advisor settings")


def default_cap(q0: int, B_max: float, S0: float, frac: float = 0.25) -> int:
    """Default per-decision cap: 25% of the position or of the shares the budget buys."""
    return max(1, math.ceil(frac * q0), int(frac * B_max / S0))


def wealth(spec: Spec, S0: float) -> float:
    """Capital at stake, ``q0 * S0 + B_max``; risk aversion is set relative to it."""
    return max(spec.q0 * S0 + spec.B_max, 1.0)


def lam_from_gamma(gamma: float, q0: int, B_max: float, S0: float) -> float:
    """Risk aversion per dollar from a relative risk aversion ``gamma``: ``gamma / (q0 S0 + B_max)``."""
    return gamma / max(q0 * S0 + B_max, 1.0)


def fraction_to_shares(a: np.ndarray, cap: int, deadzone: float = 0.1) -> np.ndarray:
    """Continuous action in [-1, 1] to shares: |a| below ``deadzone`` is HOLD, the rest maps linearly to the cap."""
    a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
    return np.rint(np.sign(a) * np.maximum(np.abs(a) - deadzone, 0.0) / (1.0 - deadzone) * cap).astype(np.int64)


def action_grid(spec: Spec) -> np.ndarray:
    """At most ``n_levels`` integer actions from ``-cap`` to ``+cap`` in whole lots, including 0, sorted by ``|u|``."""
    k = spec.cap // spec.lot
    g = np.unique(np.round(np.linspace(-k, k, spec.n_levels)).astype(np.int64)) * spec.lot
    return g[np.lexsort((g, np.abs(g)))]


def project(spec: Spec, u: np.ndarray, q: np.ndarray, b: np.ndarray, S: np.ndarray, V: float) -> np.ndarray:
    """The feasible trade closest to ``u`` (same direction, smaller size)."""
    u = np.clip(np.rint(u), -spec.cap, spec.cap).astype(np.int64)
    if not spec.allow_short:
        u = np.maximum(u, -q)
    return np.minimum(u, np.where(u > 0, spec.costs.max_buy(b, S, V), u))


def feasible(spec: Spec, grid: np.ndarray, q: np.ndarray, b: np.ndarray, S: np.ndarray, V: float) -> np.ndarray:
    """Mask of shape ``(P, A)``: which grid actions are feasible as they are."""
    P = np.broadcast(q, b, S).shape[0] if np.ndim(q) else 1
    q, b, S = (np.broadcast_to(np.atleast_1d(a), (P,)) for a in (q, b, S))
    ok = np.ones((P, len(grid)), dtype=bool)
    if not spec.allow_short:
        ok &= q[:, None] + grid[None, :] >= 0
    ok &= (grid[None, :] <= 0) | (grid[None, :] <= spec.costs.max_buy(b, S, V)[:, None])
    return ok


@dataclass
class State:
    """Batch state at the start of interval ``t``."""

    t: int
    S: np.ndarray
    q: np.ndarray
    b: np.ndarray
    S_open: float
    spent: np.ndarray
    rv: np.ndarray | None = None  # realized variance of log returns so far

    @classmethod
    def start(cls, spec: Spec, day: Day, P: int) -> State:
        return cls(0, np.full(P, day.S0), np.full(P, spec.q0, dtype=np.int64), np.full(P, float(spec.B_max)),
                   day.S0, np.zeros(P), np.zeros(P))


def step(spec: Spec, day: Day, st: State, u: np.ndarray, eps: np.ndarray,
         reward: Literal["realized", "expected"] = "realized") -> tuple[State, dict[str, np.ndarray]]:
    """Advance one interval with unit-variance innovations ``eps`` (shape ``(P,)``)."""
    t, S, q, b = st.t, st.S, st.q, st.b
    V = day.volume[t]
    u = project(spec, np.broadcast_to(u, q.shape), q, b, S, V)
    c = spec.costs.cost(u, S, V)
    spend = spec.costs.spend(u, S, V)
    b_new = b - spend
    if spec.recycle:
        b_new = np.minimum(b_new + spec.costs.proceeds(u, S, V), spec.B_max)
    q_new = q + u
    S_new = S * np.maximum(1.0 + day.mu[t] + np.sqrt(day.var[t]) * eps, 1e-6)
    risk = spec.lam * q_new.astype(float) ** 2 * S**2 * day.var[t]
    pnl = q_new * (S_new - S) - c
    exp_pnl = q_new * S * day.mu[t] - c
    terminal_cost = np.zeros_like(c)
    if t == day.n - 1 and spec.mode == "flat":
        # forced trade to the target at the close; buys still capped by the budget
        uT = project(replace(spec, cap=10**12), spec.target - q_new, q_new, b_new, S_new, day.volume[t])
        terminal_cost = spec.costs.cost(uT, S_new, day.volume[t])
        spendT = spec.costs.spend(uT, S_new, day.volume[t])
        b_new = b_new - spendT
        spend = spend + spendT
        q_new = q_new + uT
    pnl = pnl - terminal_cost
    exp_pnl = exp_pnl - terminal_cost
    r = (pnl if reward == "realized" else exp_pnl) - risk
    rv = (np.zeros_like(S) if st.rv is None else st.rv) + np.log(S_new / S) ** 2
    nxt = State(t + 1, S_new, q_new, b_new, st.S_open, st.spent + spend, rv)
    return nxt, {"u": u, "reward": r, "pnl": pnl, "cost": c + terminal_cost, "risk": risk, "spend": spend}


Policy = Callable[[State, Spec, Day], np.ndarray]


def simulate(spec: Spec, day: Day, policy: Policy, z: np.ndarray, st: State | None = None,
             first_action: np.ndarray | int | None = None, reward: Literal["realized", "expected"] = "realized",
             keep_paths: bool = False) -> dict[str, Any]:
    """Run ``policy`` on normals ``z`` of shape ``(P, n - t0)``; totals per path.

    ``first_action`` overrides the policy at the first step (used by the rollout advisor).
    """
    st = State.start(spec, day, z.shape[0]) if st is None else st
    eps = innovations(z, day.nu)
    tot = {k: np.zeros(z.shape[0]) for k in ("reward", "pnl", "cost", "risk")}
    us = []
    for j in range(eps.shape[1]):
        u = policy(st, spec, day) if (j or first_action is None) else first_action
        st, out = step(spec, day, st, u, eps[:, j], reward)
        for k in tot:
            tot[k] += out[k]
        if keep_paths:
            us.append(out["u"])
    tot["q_final"] = st.q
    tot["spent"] = st.spent
    tot["b_final"] = st.b
    if keep_paths:
        tot["u"] = np.stack(us, axis=1)
    return tot


def obs_vector(spec: Spec, day: Day, st: State, rv_so_far: np.ndarray) -> np.ndarray:
    """Features for learned policies, shape ``(P, 11)``, all of order 1.

    time remaining, inventory, remaining budget, log price relative to the open in
    day standard deviations, remaining share of the day's variance, realized
    variance so far relative to its expectation, remaining drift in standard
    deviations (0 without a validated signal), and the day features
    (VIX level / 100, VIX change, spread in bp / 10, SPY return in %).
    """
    n, P = day.n, st.S.shape[0]
    sd = day.sigma_day
    q_scale = spec.q0 + spec.B_max / day.S0 + 1.0
    var_done = day.var[: st.t].sum()
    var_rem = day.var[st.t:].sum()
    f = np.empty((P, 11))
    f[:, 0] = (n - st.t) / n
    f[:, 1] = st.q / q_scale
    f[:, 2] = st.b / spec.B_max if spec.B_max > 0 else 0.0
    f[:, 3] = np.log(st.S / st.S_open) / sd
    f[:, 4] = var_rem / sd**2
    f[:, 5] = rv_so_far / var_done - 1.0 if var_done > 0 else 0.0
    f[:, 6] = day.mu[st.t:].sum() / np.sqrt(var_rem) if var_rem > 0 else 0.0
    f[:, 7:11] = day.extra * np.array([0.01, 1.0, 0.1, 100.0])
    return f.astype(np.float32)


class InventoryEnv(gym.Env):
    """Single-episode gymnasium view of the MDP, for DQN and PPO.

    ``day_sampler(rng) -> Day`` draws a session; ``discrete`` selects the action
    grid (DQN) or a continuous fraction of the cap in [-1, 1] (PPO). Requested
    actions that are infeasible are projected; ``invalid_penalty`` (in scaled
    reward units) is subtracted when that happens, to teach DQN the mask.
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self, spec: Spec, day_sampler: Callable[[np.random.Generator], Day], discrete: bool = True,
                 reward: Literal["realized", "expected"] = "expected", reward_scale: float = 1.0,
                 invalid_penalty: float = 0.0, seed: int | None = None) -> None:
        super().__init__()
        self.spec, self.day_sampler, self.discrete = spec, day_sampler, discrete
        self.reward_mode, self.reward_scale, self.invalid_penalty = reward, reward_scale, invalid_penalty
        self.grid = action_grid(spec)
        self.action_space = (gym.spaces.Discrete(len(self.grid)) if discrete
                             else gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(11,), dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    def to_shares(self, action: Any) -> int:
        if self.discrete:
            return int(self.grid[int(action)])
        return int(fraction_to_shares(np.asarray(action).ravel()[:1], self.spec.cap)[0])

    def _obs(self) -> np.ndarray:
        return obs_vector(self.spec, self.day, self.st, np.array([self.rv]))[0]

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.day = self.day_sampler(self.rng)
        self.st = State.start(self.spec, self.day, 1)
        self.rv = 0.0
        return self._obs(), {}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        u_req = self.to_shares(action)
        eps = innovations(self.rng.standard_normal(1), self.day.nu)
        S_prev = self.st.S.copy()
        self.st, out = step(self.spec, self.day, self.st, np.array([u_req]), eps, self.reward_mode)
        self.rv += float(np.log(self.st.S / S_prev)[0] ** 2)
        r = float(out["reward"][0]) * self.reward_scale
        if int(out["u"][0]) != u_req:
            r -= self.invalid_penalty
        done = self.st.t >= self.day.n
        return self._obs(), r, done, False, {"u": int(out["u"][0]), "spend": float(out["spend"][0])}


def with_spec(spec: Spec, **kw: Any) -> Spec:
    """A copy of ``spec`` with fields replaced."""
    return replace(spec, **kw)
