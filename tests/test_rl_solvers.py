"""DP, FQI, baselines and the rollout advisor on small problems."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mclab.rl import baselines, dp_solver, fqi, rollout_advisor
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


def test_day_gate_follows_small_steps(zero):
    """Each step of the plan is worth little, but the plan as a whole beats holding: the live rule acts on it."""
    spec, day, sol = zero
    st = State(0, np.array([100.0]), np.array([spec.q0]), np.array([float(spec.B_max)]), 100.0, np.zeros(1))
    kw = dict(n_paths=512, n_rep=8)
    a = advise(spec, day, st, sol.policy, min_gain=0.0, **kw)
    plan = sol.value(0, 100.0, spec.q0, spec.B_max)
    hold = -spec.lam * (spec.q0 * 100.0) ** 2 * (day.var * np.cumprod(np.r_[1.0, 1.0 + day.var[:-1]])).sum()
    i = int(np.argmax(a.day_gain))
    assert a.day_gain[i] == pytest.approx(plan - hold, rel=0.02)  # the exact DP value over the exact hold value
    assert a.u < 0 and a.gain[i] < a.day_gain[i]
    between = (a.gain[i] + a.day_gain[i]) / 2  # larger than the step gain, smaller than the day gain
    assert advise(spec, day, st, sol.policy, min_gain=between, **kw).u == a.u
    assert advise(spec, day, st, sol.policy, min_gain=between, gate="step", **kw).u == 0
    stop = advise(spec, day, st, sol.policy, min_gain=2 * a.day_gain[i], **kw)  # not worth acting on at all
    assert stop.u == 0 and "minimum" in stop.reason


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


def test_hold_value_matches_simulation_in_both_modes():
    for mode in ("hold", "flat"):
        spec, day = small(mode=mode, target=0)
        st = State.start(spec, day, 20_000)
        z = np.random.default_rng(5).standard_normal((20_000, day.n))
        r = simulate(spec, day, rollout_advisor._never, z, st=st, reward="expected")["reward"]
        one = State.start(spec, day, 1)
        exact = float(rollout_advisor.hold_value(spec, day, one)[0])
        assert abs(r.mean() - exact) < 4 * r.std() / np.sqrt(len(r)) + 1e-9


def test_live_rule_respects_limits_and_holds_below_the_minimum():
    spec, day = small()
    dp = dp_solver.solve(spec, day, nb=3)
    z = np.random.default_rng(6).standard_normal((500, day.n))
    out = simulate(spec, day, rollout_advisor.live_rule(dp, 0.0), z, keep_paths=True)
    assert out["spent"].max() <= spec.B_max and out["q_final"].min() >= 0
    assert np.all(simulate(spec, day, rollout_advisor.live_rule(dp, 1e9), z, keep_paths=True)["u"] == 0)


def test_lots_stay_close_to_the_share_by_share_solution():
    day = gbm_day(50.0, 0.02, dt=30)
    base = Spec(q0=1003, B_max=5000.0, cap=250, lam=2e-5, costs=CostModel(2e-4, 0.1, 0.0))
    fine, coarse = dp_solver.solve(base, day, nb=3), dp_solver.solve(replace(base, lot=5), day, nb=3)
    z = np.random.default_rng(7).standard_normal((4000, day.n))
    a = simulate(base, day, fine.policy, z, reward="expected")["reward"].mean()
    out = simulate(base, day, coarse.policy, z, reward="expected", keep_paths=True)
    hold = simulate(base, day, rollout_advisor._never, z, reward="expected")["reward"].mean()
    assert np.all(out["u"] % 5 == 0) and a - out["reward"].mean() < 0.01 * (a - hold)
