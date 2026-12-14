"""DP, FQI, baselines and the rollout advisor on small problems."""

from __future__ import annotations

import numpy as np
import pytest

from mclab.rl import baselines, dp_solver, fqi
from mclab.rl.costs import CostModel
from mclab.rl.env import Spec, State, lam_from_gamma, simulate
from mclab.rl.market import gbm_day
from mclab.rl.rollout_advisor import advise


def small(mu_day: float = 0.0, gamma: float = 2.0, B: float = 1000.0, **kw):
    day = gbm_day(100.0, 0.02, dt=30, mu_day=mu_day, daily_volume=1e5)
    spec = Spec(q0=20, B_max=B, cap=5, lam=lam_from_gamma(gamma, 20, B, 100.0), costs=CostModel(5e-4, 0.1, 0.0),
                **kw)
    return spec, day


@pytest.fixture(scope="module")
def zero():
    spec, day = small()
    return spec, day, dp_solver.solve(spec, day)


def test_dp_value_matches_simulation(zero):
    spec, day, sol = zero
    z = np.random.default_rng(0).standard_normal((20000, day.n))
    r = simulate(spec, day, sol.policy, z, reward="expected")["reward"]
    v0 = sol.value(0, day.S0, spec.q0, spec.B_max)
    assert abs(r.mean() - v0) < 1e-3 * abs(v0) + 4 * r.std() / np.sqrt(len(r))
    hold = simulate(spec, day, baselines.hold, z, reward="expected")["reward"].mean()
    assert v0 > hold


def test_zero_drift_never_buys(zero):
    """Key sanity check: with zero drift the optimal policy only holds or reduces risk."""
    spec, day, sol = zero
    for t in range(day.n):
        assert (dp_solver.policy_table(sol, t) <= 0).all()
    st = State(3, np.array([100.0]), np.array([20]), np.array([1000.0]), 100.0, np.zeros(1))
    adv = advise(spec, day, st, sol.policy, n_paths=512, n_rep=8)
    assert adv.u <= 0
    assert np.all(adv.gain[adv.actions > 0] < 0)


def test_no_risk_aversion_means_hold():
    spec, day = small(gamma=0.0)
    sol = dp_solver.solve(spec, day)
    for t in range(day.n):
        assert (dp_solver.policy_table(sol, t) == 0).all()


def test_drift_buys_within_budget():
    spec, day = small(mu_day=0.02, gamma=0.0)
    sol = dp_solver.solve(spec, day)
    z = np.random.default_rng(1).standard_normal((2000, day.n))
    out = simulate(spec, day, sol.policy, z, keep_paths=True)
    assert out["u"][:, 0].min() > 0
    assert out["spent"].max() <= spec.B_max
    assert out["spent"].mean() > 0.9 * spec.B_max
    st = State.start(spec, day, 1)
    adv = advise(spec, day, st, sol.policy, n_paths=512, n_rep=8, min_gain=0.0)
    assert adv.u > 0 and adv.lo[adv.actions == adv.u][0] > 0


def test_fqi_agrees_with_dp(zero):
    spec, day, sol = zero
    f = fqi.solve(spec, day, n_samples=8000, seed=0)
    agree = []
    for t in range(day.n):
        a = dp_solver.policy_table(sol, t)
        Q, B, X = (v.ravel() for v in np.meshgrid(sol.q_grid, sol.b_grid, sol.x_grid, indexing="ij"))
        b = f.actions[dp_solver.greedy(f.q_values(t, day.S0 * np.exp(X), Q, B), f.actions)].reshape(a.shape)
        agree.append((a == b).mean())
    assert np.mean(agree) > 0.9


def test_baseline_schedules():
    spec, day = small(mode="flat", target=0)
    traj = baselines.ac_trajectory(spec, day)
    assert traj[0] == spec.q0 and abs(traj[-1]) < 1e-9 and np.all(np.diff(traj) <= 1e-12)
    z = np.random.default_rng(2).standard_normal((200, day.n))
    for pol in (baselines.twap, baselines.almgren_chriss(spec, day), baselines.myopic_mc(64)):
        out = simulate(spec, day, pol, z)
        assert np.all(out["q_final"] == 0)


def test_sb3_agents_train_and_respect_constraints():
    from mclab.rl import agents
    spec, day = small(mu_day=0.02)
    z = np.random.default_rng(4).standard_normal((256, day.n))
    for discrete in (True, False):
        if discrete:
            m = agents.train_dqn(spec, lambda r: day, 400, 0, 0.1, learning_starts=100, buffer_size=1000)
        else:
            m = agents.train_ppo(spec, lambda r: day, 512, 0, 0.1, n_envs=2, n_steps=128, batch_size=64)
        out = simulate(spec, day, agents.sb3_policy(m, discrete), z, keep_paths=True)
        assert out["spent"].max() <= spec.B_max and out["q_final"].min() >= 0
        assert np.abs(out["u"]).max() <= spec.cap
