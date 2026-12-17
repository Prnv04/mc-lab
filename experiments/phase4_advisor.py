"""Phase 4: risk-aversion calibration and solver comparison in the GBM environment.

1. Calibrate the relative risk aversion ``gamma`` (``lam = gamma / (q0 S0 + B_max)``)
   so that "Medium" halves the variance of end-of-day P&L relative to holding.
2. In two GBM environments (zero drift, and a known positive drift where buying
   pays and the budget binds) compare exact DP, FQI/LSMC, DQN, PPO, the rollout
   advisor and the baselines, all evaluated on the same simulated paths (CRN).

Writes ``results/phase4/``: gamma_calibration.csv, policy_values.csv,
dp_fqi_agreement.csv, acceptance.json, summary.md, config.json.
Usage: python experiments/phase4_advisor.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from mclab.config import path
from mclab.rl import agents, baselines, dp_solver, fqi
from mclab.rl.costs import CostModel
from mclab.rl.env import Spec, State, default_cap, lam_from_gamma, simulate
from mclab.rl.market import gbm_day
from mclab.rl.rollout_advisor import advise

SEEDS = [0, 1, 2, 3, 4]
WORKERS = 6  # parallel agent training processes (the machine has 12 logical cores, shared)
REF = dict(S0=500.0, sigma_day=0.012, q0=200, B_max=50_000.0, half_spread=2e-4, eta=0.1, daily_volume=7.8e6, dt=5)
ENVS = {"zero_drift": 0.0, "drift": 0.004}
TIE_USD = 0.01  # FQI "agrees up to ties" if its action is within this many dollars of the DP optimum
OUT = path("results") / "phase4"
# low exploration noise and plain Monte Carlo returns (GAE lambda 1): with the default noise the
# cost of exploring trades swamped value differences of a few dollars (see PROGRESS.md)
PPO_KW = dict(learning_rate=1e-4, gae_lambda=1.0, policy_kwargs={"net_arch": [128, 128], "log_std_init": -2.5})


def make(gamma: float, mu_day: float) -> tuple[Spec, object]:
    r = REF
    day = gbm_day(r["S0"], r["sigma_day"], dt=r["dt"], mu_day=mu_day, daily_volume=r["daily_volume"])
    spec = Spec(q0=r["q0"], B_max=r["B_max"], cap=default_cap(r["q0"], r["B_max"], r["S0"]),
                lam=lam_from_gamma(gamma, r["q0"], r["B_max"], r["S0"]), costs=CostModel(r["half_spread"], r["eta"]))
    return spec, day


def evaluate(spec: Spec, day, policy, z: np.ndarray) -> dict[str, float]:
    """Value (expected-reward form, CRN) and realized P&L statistics on the same paths."""
    e = simulate(spec, day, policy, z, reward="expected")
    r = simulate(spec, day, policy, z, reward="realized")
    pnl = r["pnl"]
    tail = np.sort(pnl)[: max(1, len(pnl) // 20)]
    return {"value": e["reward"].mean(), "value_se": e["reward"].std(ddof=1) / np.sqrt(len(z)),
            "pnl_mean": pnl.mean(), "pnl_std": pnl.std(ddof=1), "cvar95": tail.mean(),
            "max_spent": float(r["spent"].max()), "budget_violations": int((r["spent"] > spec.B_max).sum())}


def calibrate_gamma(gammas: np.ndarray, n_paths: int) -> tuple[float, pd.DataFrame]:
    z = np.random.default_rng(2024).standard_normal((n_paths, 390 // REF["dt"]))
    rows = []
    for g in gammas:
        spec, day = make(g, 0.0)
        sol = dp_solver.solve(spec, day)
        dp = simulate(spec, day, sol.policy, z)["pnl"]
        hold = simulate(spec, day, baselines.hold, z)["pnl"]
        rows.append({"gamma": g, "lam_per_usd": spec.lam, "var_ratio": dp.var() / hold.var(),
                     "mean_pnl_dp": dp.mean(), "mean_pnl_hold": hold.mean()})
        print(f"  gamma {g:.3g}: variance ratio {rows[-1]['var_ratio']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    lg, vr = np.log(df["gamma"].to_numpy()), df["var_ratio"].to_numpy()
    i = int(np.argmax(vr < 0.5))
    if i == 0:
        raise RuntimeError("variance ratio is below 0.5 for every gamma on the grid")
    g_med = float(np.exp(np.interp(0.5, [vr[i], vr[i - 1]], [lg[i], lg[i - 1]])))
    return g_med, df


def agreement(dp: dp_solver.DPSolution, f: fqi.FQISolution, x_sd: float = 3.0) -> tuple[float, float]:
    """Share of grid states (|x| <= 3 day sd, all t) where FQI picks the DP action, strictly and up to ties."""
    Qg, Bg, Xg = (v.ravel() for v in np.meshgrid(dp.q_grid, dp.b_grid, dp.x_grid, indexing="ij"))
    sel = np.abs(Xg) <= x_sd * dp.day.sigma_day
    S = dp.day.S0 * np.exp(Xg[sel])
    strict, ties = [], []
    for t in range(dp.day.n):
        Qd = dp.q_values(t, S, Qg[sel], Bg[sel])
        a_dp = dp_solver.greedy(Qd, dp.actions)
        a_f = dp_solver.greedy(f.q_values(t, S, Qg[sel], Bg[sel]), f.actions)
        strict.append(np.mean(a_dp == a_f))
        rows = np.arange(len(a_dp))
        ties.append(np.mean(Qd[rows, a_f] >= Qd[rows, a_dp] - TIE_USD))
    return float(np.mean(strict)), float(np.mean(ties))


def train_eval(job: tuple) -> dict:
    """Train one agent (in a worker process) and evaluate it on the shared CRN paths."""
    algo, seed, gamma, mu, steps, scale, n_eval, env_name = job
    spec, day = make(gamma, mu)
    z = np.random.default_rng(999).standard_normal((n_eval, day.n))
    t0 = time.time()
    if algo == "dqn":
        m = agents.train_dqn(spec, lambda r: day, steps, seed, scale, learning_starts=min(5_000, steps // 2))
    else:
        m = agents.train_ppo(spec, lambda r: day, steps, seed, scale, **PPO_KW)
    secs = time.time() - t0
    res = evaluate(spec, day, agents.sb3_policy(m, algo == "dqn"), z)
    return {"env": env_name, "policy": algo, "seed": seed, "train_s": secs, **res}


def rollout_check(spec: Spec, day, dp, f, n_states: int, env: str, seed: int = 7) -> list[dict]:
    """Advice at random states versus DP: loss of the chosen action in DP Q-values (USD, >= 0)."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_states):
        t = int(rng.integers(0, day.n - 1))
        q = int(rng.integers(0, spec.q0 + 1))
        b = float(rng.uniform(0, spec.B_max))
        S = day.S0 * float(np.exp(rng.normal(0, day.sigma_day * np.sqrt((t + 1) / day.n))))
        st = State(t, np.array([S]), np.array([q]), np.array([b]), day.S0, np.zeros(1))
        Qd = dp.q_values(t, st.S, st.q, st.b)[0]
        best = Qd.max()
        adv = advise(spec, day, st, f.policy, n_paths=1024, n_rep=8, seed=k, gate="step")
        a_f = int(f.actions[dp_solver.greedy(f.q_values(t, st.S, st.q, st.b), f.actions)[0]])
        a_dp = int(dp.actions[dp_solver.greedy(Qd[None, :], dp.actions)[0]])
        idx = {int(a): i for i, a in enumerate(dp.actions)}
        out.append({"env": env, "t": t, "q": q, "b": b, "S": S, "a_dp": a_dp, "a_fqi": a_f, "a_rollout": adv.u,
                    "loss_fqi": best - Qd[idx[a_f]], "loss_rollout": best - Qd[idx[adv.u]],
                    "rollout_is_hold": adv.u == 0, "dp_is_hold": a_dp == 0})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny settings, only to check the script runs")
    args = ap.parse_args()
    quick = args.quick or args.smoke
    seeds = SEEDS[:2] if quick else SEEDS
    n_eval = 2**8 if args.smoke else 2**12 if quick else 2**14
    steps = ({"dqn": 600, "ppo": 1024} if args.smoke else
             {"dqn": 30_000, "ppo": 50_000} if quick else {"dqn": 300_000, "ppo": 600_000})
    n_roll = 2 if args.smoke else 10 if quick else 40
    n_fqi = 2000 if args.smoke else 20000
    global OUT
    if args.smoke:
        OUT = OUT.parent / "phase4_smoke"
    OUT.mkdir(parents=True, exist_ok=True)

    print("1. calibrating gamma", flush=True)
    gammas = np.geomspace(0.3, 10.0, 3) if args.smoke else np.geomspace(0.1, 30.0, 6 if quick else 13)
    g_med, gdf = calibrate_gamma(gammas, 2**8 if args.smoke else 2**12 if quick else 2**14)
    presets = {"low": g_med / 10, "medium": g_med, "high": g_med * 10}
    gdf.to_csv(OUT / "gamma_calibration.csv", index=False)
    print(f"  medium gamma = {g_med:.4f}", flush=True)

    rows, agree_rows, roll_rows = [], [], []
    for env_name, mu in ENVS.items():
        print(f"2. environment {env_name}", flush=True)
        spec, day = make(g_med, mu)
        z = np.random.default_rng(999).standard_normal((n_eval, day.n))
        t0 = time.time()
        dp = dp_solver.solve(spec, day, nb=21)
        v0 = dp.value(0, day.S0, spec.q0, spec.B_max)
        hold_v = evaluate(spec, day, baselines.hold, z)["value"]
        scale = 1.0 / max(abs(hold_v), 1.0)

        def add(name, seed, policy, secs, _spec=spec, _day=day, _z=z, _env=env_name):
            res = evaluate(_spec, _day, policy, _z)
            rows.append({"env": _env, "policy": name, "seed": seed, "train_s": secs, **res})
            print(f"  {name} seed {seed}: value {res['value']:.3f} +/- {res['value_se']:.3f}", flush=True)

        add("dp", 0, dp.policy, time.time() - t0)
        rows[-1]["dp_grid_value"] = v0
        add("hold", 0, baselines.hold, 0.0)
        add("twap", 0, baselines.twap, 0.0)
        add("almgren_chriss", 0, baselines.almgren_chriss(spec, day), 0.0)
        add("myopic_mc", 0, baselines.myopic_mc(256, seed=0), 0.0)
        fsols = {}
        for s in seeds:
            t0 = time.time()
            f = fqi.solve(spec, day, n_samples=n_fqi, degree=4, seed=s)
            fsols[s] = f
            add("fqi", s, f.policy, time.time() - t0)
            st, ti = agreement(dp, f)
            agree_rows.append({"env": env_name, "seed": s, "strict": st, "up_to_ties": ti})
            print(f"    agreement strict {st:.3f}, up to ties {ti:.3f}", flush=True)
        jobs = [(algo, s, g_med, mu, steps[algo], scale, n_eval, env_name) for algo in ("dqn", "ppo") for s in seeds]
        with ProcessPoolExecutor(max_workers=min(WORKERS, len(jobs))) as pool:
            for row in pool.map(train_eval, jobs):
                rows.append(row)
                print(f"  {row['policy']} seed {row['seed']}: value {row['value']:.3f} +/- {row['value_se']:.3f} "
                      f"({row['train_s']:.0f} s)", flush=True)
        # the rollout advisor costs a full simulation per decision, so it is checked state by state:
        # at random states, the loss (DP Q-values, USD) of its choice against FQI's greedy choice
        roll_rows.extend(rollout_check(spec, day, dp, fsols[seeds[0]], n_roll, env_name))
        rr = pd.DataFrame([r for r in roll_rows if r["env"] == env_name])
        print(f"  rollout: mean loss {rr['loss_rollout'].mean():.4f} vs FQI {rr['loss_fqi'].mean():.4f} USD", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "policy_values.csv", index=False)
    pd.DataFrame(roll_rows).to_csv(OUT / "rollout_check.csv", index=False)
    adf = pd.DataFrame(agree_rows)
    adf.to_csv(OUT / "dp_fqi_agreement.csv", index=False)
    write_summary(df, adf, gdf, presets, quick, pd.DataFrame(roll_rows))
    (OUT / "config.json").write_text(json.dumps({"REF": REF, "ENVS": ENVS, "seeds": seeds, "n_eval": n_eval,
                                                 "steps": steps, "quick": quick, "tie_usd": TIE_USD}, indent=2))


def write_summary(df: pd.DataFrame, adf: pd.DataFrame, gdf: pd.DataFrame, presets: dict, quick: bool,
                  roll: pd.DataFrame) -> None:
    lines = ["# Phase 4: advisor solvers in the GBM environment", "",
             "Generated by `experiments/phase4_advisor.py`" + (" --quick" if quick else "") + ".", "",
             "## Risk aversion", "",
             "`lam = gamma / (q0 * S0 + B_max)` per dollar. Medium gamma halves the variance of end-of-day P&L "
             "relative to holding on the reference position (200 shares at 500 USD, budget 50,000 USD, "
             "1.2% open-to-close volatility, 2 bp half-spread). Low and High are Medium / 10 and x 10.", "",
             "| preset | gamma |", "|---|---|"]
    lines += [f"| {k} | {v:.4g} |" for k, v in presets.items()]
    lines += ["", "Calibration grid (`gamma_calibration.csv`):", "", gdf.to_markdown(index=False, floatfmt=".4g"), ""]
    acc: dict = {"gamma": presets}
    for env in df["env"].unique():
        d = df[df["env"] == env]
        full = d
        g = full.groupby("policy")
        tab = g.agg(value=("value", "mean"), value_std=("value", "std"), value_se=("value_se", "mean"),
                    pnl_mean=("pnl_mean", "mean"), pnl_std=("pnl_std", "mean"), cvar95=("cvar95", "mean"),
                    budget_violations=("budget_violations", "sum"), n_seeds=("seed", "count"))
        v_dp = tab.loc["dp", "value"]
        v_hold = tab.loc["hold", "value"]
        per_seed = full.assign(gap_closed=(full["value"] - v_hold) / (v_dp - v_hold), ratio=full["value"] / v_dp)
        gs = per_seed.groupby("policy")
        tab["gap_closed"] = gs["gap_closed"].mean()
        tab["gap_closed_std"] = gs["gap_closed"].std()
        tab["ratio_to_dp"] = gs["ratio"].mean()
        tab = tab.sort_values("value", ascending=False)
        lines += [f"## Environment: {env}", "",
                  "Value = expected mean-variance objective (USD) on the same 2^14 paths for every policy; "
                  "value_std is the spread over training seeds, value_se the simulation error. gap_closed = "
                  "(V - V_hold) / (V_dp - V_hold). DP is exact on its 21-level action grid (DQN uses the same grid); "
                  "PPO picks any integer trade up to the cap, so it can exceed the DP value.", "", tab.reset_index().to_markdown(index=False, floatfmt=".4g"), ""]
        rc = roll[roll["env"] == env]
        if len(rc):
            lines += [f"Rollout advisor (FQI base, 1,024 CRN paths per decision, HOLD unless the 90% lower bound "
                      f"is above 0 and the gain above 1 USD) at {len(rc)} random states: mean loss against the DP "
                      f"optimum {rc['loss_rollout'].mean():.4f} USD (FQI greedy: {rc['loss_fqi'].mean():.4f} USD); "
                      f"same action as DP in {np.mean(rc['a_rollout'] == rc['a_dp']):.2f} of states "
                      f"(FQI greedy {np.mean(rc['a_fqi'] == rc['a_dp']):.2f}).", ""]
        a = adf[adf["env"] == env]
        lines += [f"DP vs FQI agreement over grid states: strict {a['strict'].mean():.3f} +/- {a['strict'].std():.3f}, "
                  f"up to ties ({TIE_USD} USD) {a['up_to_ties'].mean():.3f} +/- {a['up_to_ties'].std():.3f}.", ""]
        acc[env] = {"dp_value": v_dp, "hold_value": v_hold,
                    "fqi_agreement_strict": a["strict"].mean(), "fqi_agreement_up_to_ties": a["up_to_ties"].mean(),
                    "dqn_gap_closed": tab.loc["dqn", "gap_closed"], "ppo_gap_closed": tab.loc["ppo", "gap_closed"],
                    "dqn_ratio_to_dp": tab.loc["dqn", "ratio_to_dp"], "ppo_ratio_to_dp": tab.loc["ppo", "ratio_to_dp"],
                    "budget_violations": int(d["budget_violations"].sum())}
    acc["zero_drift_dp_buys"] = int(df[(df["env"] == "zero_drift") & (df["policy"] == "dp")]["max_spent"].iloc[0] > 0)
    (OUT / "acceptance.json").write_text(json.dumps(acc, indent=2, default=float))
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
