"""The advisor environment: costs, hard constraints and the budget cap."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mclab.rl.costs import CostModel
from mclab.rl.env import (
    InventoryEnv,
    Spec,
    State,
    action_grid,
    default_cap,
    feasible,
    project,
    simulate,
    step,
)
from mclab.rl.market import gbm_day, price_paths


def random_policy(rng: np.random.Generator, spread: int):
    def pol(s: State, spec: Spec, day) -> np.ndarray:
        return rng.integers(-spread, spread + 1, size=s.q.shape)
    return pol


def test_max_buy_is_tight():
    c = CostModel(half_spread=3e-4, eta=0.2, fee=0.005)
    rng = np.random.default_rng(0)
    b = rng.uniform(0, 1e5, 5000)
    S = rng.uniform(5, 2000, 5000)
    u = c.max_buy(b, S, 2e4)
    assert np.all(c.spend(u, S, 2e4) <= b)
    assert np.all(c.spend(u + 1, S, 2e4) > b)


def test_cost_and_execution_price():
    c = CostModel(half_spread=1e-4, eta=0.5, fee=0.01)
    # 100 shares at 50 with V = 1e4: price impact 0.5 * 100 / 1e4 = 0.5%
    assert c.cost(np.array([100]), np.array([50.0]), 1e4)[0] == pytest.approx(100 * (50 * (1e-4 + 5e-3) + 0.01))
    assert c.spend(np.array([-100]), np.array([50.0]), 1e4)[0] == 0.0
    assert c.proceeds(np.array([-100]), np.array([50.0]), 1e4)[0] == pytest.approx(5000 - 25.5 - 1.0)


def test_grid_and_projection():
    spec = Spec(q0=40, B_max=1000.0, cap=10, lam=0.0)
    g = action_grid(spec)
    assert len(g) <= 21 and g[0] == 0 and set(g) >= {-10, 10}
    q = np.array([3, 40, 40])
    b = np.array([1000.0, 0.0, 1000.0])
    S = np.array([100.0, 100.0, 100.0])
    u = project(spec, np.array([-10, 5, 25]), q, b, S, 1e6)
    assert list(u) == [-3, 0, 9]  # no short, empty budget, cap then budget (9 x 100 x 1.0002 + impact)
    m = feasible(spec, g, q, b, S, 1e6)
    assert m[:, g == 0].all()
    assert not m[1, g > 0].any()


@settings(max_examples=50, deadline=None)
@given(q0=st.integers(0, 500), B_max=st.floats(0, 2e5), S0=st.floats(1.0, 3000.0), frac=st.floats(0.05, 1.0),
       hs=st.floats(0, 5e-3), eta=st.floats(0, 1.0), fee=st.floats(0, 0.05), dt=st.sampled_from([1, 5]),
       mode=st.sampled_from(["hold", "flat"]), seed=st.integers(0, 2**31 - 1))
def test_budget_cap_never_violated(q0, B_max, S0, frac, hs, eta, fee, dt, mode, seed):
    """Property test: 50 examples x 2,000 episodes = 10^5 random episodes."""
    rng = np.random.default_rng(seed)
    cap = default_cap(q0, B_max, S0, frac)
    spec = Spec(q0=q0, B_max=B_max, cap=cap, lam=1e-6, costs=CostModel(hs, eta, fee), mode=mode,
                target=int(rng.integers(0, q0 + 1)))
    day = gbm_day(S0, 0.03, dt=dt, daily_volume=float(rng.uniform(1e4, 1e7)))
    z = rng.standard_normal((2000, day.n))
    out = simulate(spec, day, random_policy(rng, 3 * cap), z)
    assert np.all(out["spent"] <= B_max * (1 + 1e-12) + 1e-9)
    assert np.all(out["b_final"] >= -1e-9)
    assert np.all(out["q_final"] >= 0)


def test_cap_integer_and_short_constraints():
    rng = np.random.default_rng(1)
    spec = Spec(q0=30, B_max=5000.0, cap=7, lam=0.0)
    day = gbm_day(100.0, 0.02)
    out = simulate(spec, day, random_policy(rng, 50), rng.standard_normal((500, day.n)), keep_paths=True)
    assert np.all(np.abs(out["u"]) <= 7)
    assert out["u"].dtype.kind == "i"
    q = spec.q0 + np.cumsum(out["u"], axis=1)
    assert np.all(q >= 0)


def test_flat_mode_hits_target_when_affordable():
    rng = np.random.default_rng(2)
    spec = Spec(q0=50, B_max=1e6, cap=10, lam=0.0, mode="flat", target=50)
    day = gbm_day(100.0, 0.02)
    out = simulate(spec, day, random_policy(rng, 10), rng.standard_normal((300, day.n)))
    assert np.all(out["q_final"] == 50)
    spec0 = Spec(q0=50, B_max=0.0, cap=10, lam=0.0, mode="flat", target=0)
    out0 = simulate(spec0, day, random_policy(rng, 10), rng.standard_normal((300, day.n)))
    assert np.all(out0["q_final"] == 0)


def test_hold_pnl_and_expected_reward():
    """Holding: P&L is q0 (S_T - S_0); the expected-reward version has the same mean."""
    rng = np.random.default_rng(3)
    spec = Spec(q0=10, B_max=0.0, cap=5, lam=2e-6)
    day = gbm_day(200.0, 0.02, mu_day=0.001)
    z = rng.standard_normal((4000, day.n))
    hold = simulate(spec, day, lambda s, sp, d: np.zeros_like(s.q), z)
    S = price_paths(day, z)
    np.testing.assert_allclose(hold["pnl"], 10 * (S[:, -1] - S[:, 0]), atol=1e-9)
    hold_e = simulate(spec, day, lambda s, sp, d: np.zeros_like(s.q), z, reward="expected")
    se = hold["reward"].std() / np.sqrt(len(z))
    assert abs(hold["reward"].mean() - hold_e["reward"].mean()) < 4 * se
    assert hold_e["reward"].std() < 0.05 * hold["reward"].std()


def test_step_reward_formula():
    spec = Spec(q0=10, B_max=1e4, cap=5, lam=1e-5, costs=CostModel(1e-3, 0.0, 0.0))
    day = gbm_day(100.0, 0.02)
    st0 = State.start(spec, day, 1)
    st1, out = step(spec, day, st0, np.array([2]), np.array([0.5]))
    S1 = 100 * (1 + 0.02 / np.sqrt(78) * 0.5)
    assert st1.q[0] == 12
    expect = 12 * (S1 - 100) - 2 * 100 * 1e-3 - 1e-5 * 144 * 100**2 * day.var[0]
    assert out["reward"][0] == pytest.approx(expect)
    assert st1.b[0] == pytest.approx(1e4 - 2 * 100 * (1 + 1e-3))


def test_gym_env_runs_and_respects_budget():
    spec = Spec(q0=20, B_max=3000.0, cap=10, lam=1e-6)
    for discrete in (True, False):
        env = InventoryEnv(spec, lambda r: gbm_day(100.0, 0.02), discrete=discrete, seed=0)
        obs, _ = env.reset(seed=0)
        assert obs.shape == (11,) and np.all(np.isfinite(obs))
        spent, done, n = 0.0, False, 0
        while not done:
            obs, r, done, _, info = env.step(env.action_space.sample())
            spent += info["spend"]
            n += 1
            assert np.isfinite(r) and np.all(np.isfinite(obs))
        assert n == 78 and spent <= 3000.0
