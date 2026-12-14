"""E5: variance-reduced policy evaluation in the advisor MDP.

A fixed policy's value ``V(s0)`` is estimated from ``n`` simulated episodes with:

- ``plain``: pseudo-random paths, realized rewards;
- ``antithetic``: pairs ``(Z, -Z)``;
- ``rqmc``: one scrambled Sobol point set over the 78 interval shocks;
- ``terminal_cv``: control variate ``q0 (S_T - S_0)`` (known mean), coefficient from a pilot;
- ``martingale_cv``: realized P&L replaced by its conditional mean (the martingale
  increment ``q' (S' - S - S mu)`` is a zero-mean control with coefficient 1);
- ``martingale_cv+rqmc+antithetic``: all three.

Policy differences ``V(pi1) - V(pi2)``: independent paths vs common random numbers
(CRN), with and without the martingale control variate.

Off-policy evaluation: episodes from an epsilon-greedy behaviour policy around
FQI evaluate an epsilon-greedy target around DP with per-decision importance
sampling (ordinary and weighted), against on-policy Monte Carlo of the target.

Each estimator is replicated ``N_REP`` times per seed (5 seeds); reported are
variance ratios against ``plain`` at equal episodes, and the efficiency gain at
equal time. Writes ``results/E5/``.
Usage: python experiments/e5_policy_eval.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from phase4_advisor import make  # noqa: E402

from mclab.config import path  # noqa: E402
from mclab.mc.rng import antithetic_normals, generator, pseudo_normals, sobol_normals  # noqa: E402
from mclab.rl import baselines, dp_solver, fqi  # noqa: E402
from mclab.rl.env import Spec, State, action_grid, feasible, simulate, step  # noqa: E402
from mclab.rl.market import Day, price_paths  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
GAMMA = json.loads((path("results") / "phase4" / "acceptance.json").read_text())["gamma"]["medium"]
ENVS = {"zero_drift": 0.0, "drift": 0.004}
OUT = path("results") / "E5"


def normals(kind: str, n: int, d: int, seed: int) -> np.ndarray:
    if kind == "antithetic":
        return antithetic_normals(n, d, seed)
    if kind == "rqmc":
        return sobol_normals(n, d, seed)
    if kind == "rqmc_anti":
        z = sobol_normals(n // 2, d, seed)
        return np.concatenate([z, -z])
    return pseudo_normals(n, d, seed)


def terminal_mean(spec: Spec, day: Day) -> float:
    return spec.q0 * day.S0 * (np.prod(1.0 + day.mu) - 1.0)


def value_estimators(spec: Spec, day: Day, policy, n: int, seed: int, beta_tcv: float) -> dict[str, tuple[float, float]]:
    """One estimate per method: (estimate, seconds)."""
    out = {}
    d = day.n
    for name, kind, rew in (("plain", "pseudo", "realized"), ("antithetic", "antithetic", "realized"),
                            ("rqmc", "rqmc", "realized"), ("martingale_cv", "pseudo", "expected"),
                            ("martingale_cv+rqmc+antithetic", "rqmc_anti", "expected")):
        t0 = time.perf_counter()
        z = normals(kind, n, d, seed)
        r = simulate(spec, day, policy, z, reward=rew)["reward"]
        out[name] = (float(r.mean()), time.perf_counter() - t0)
    t0 = time.perf_counter()
    z = pseudo_normals(n, d, seed)
    r = simulate(spec, day, policy, z)["reward"]
    S = price_paths(day, z)
    X = spec.q0 * (S[:, -1] - S[:, 0])
    out["terminal_cv"] = (float((r - beta_tcv * (X - terminal_mean(spec, day))).mean()), time.perf_counter() - t0)
    return out


def pilot_beta(spec: Spec, day: Day, policy, seed: int, n: int = 2048) -> float:
    z = pseudo_normals(n, day.n, seed + 10**6)
    r = simulate(spec, day, policy, z)["reward"]
    S = price_paths(day, z)
    X = spec.q0 * (S[:, -1] - S[:, 0])
    c = np.cov(r, X)
    return float(c[0, 1] / c[1, 1])


def diff_estimators(spec: Spec, day: Day, p1, p2, n: int, seed: int) -> dict[str, float]:
    z1, z2 = pseudo_normals(n, day.n, seed), pseudo_normals(n, day.n, seed + 7)
    out = {}
    for rew in ("realized", "expected"):
        a = simulate(spec, day, p1, z1, reward=rew)["reward"].mean()
        b_ind = simulate(spec, day, p2, z2, reward=rew)["reward"].mean()
        b_crn = simulate(spec, day, p2, z1, reward=rew)["reward"].mean()
        tag = "" if rew == "realized" else "+martingale_cv"
        out["independent" + tag] = a - b_ind
        out["crn" + tag] = a - b_crn
    return out


def eps_probs(greedy_idx: np.ndarray, ok: np.ndarray, eps: float) -> np.ndarray:
    """Epsilon-greedy action probabilities over the feasible grid actions, shape ``(P, A)``."""
    k = ok.sum(axis=1, keepdims=True)
    p = eps * ok / k
    p[np.arange(len(greedy_idx)), greedy_idx] += 1.0 - eps
    return p


def off_policy(spec: Spec, day: Day, behave, target, eps_b: float, eps_t: float, n: int, seed: int,
               on_policy: bool = False) -> dict[str, float]:
    """Per-decision IS estimates of the target's value from behaviour episodes (or on-policy MC)."""
    rng = generator(seed)
    grid = action_grid(spec)
    z = pseudo_normals(n, day.n, seed)
    st = State.start(spec, day, n)
    rho = np.ones(n)
    tot = {"realized": np.zeros(n), "expected": np.zeros(n)}
    wsum_terms = {"realized": [], "expected": []}
    rhos = []
    for t in range(day.n):
        ok = feasible(spec, grid, st.q, st.b, st.S, day.volume[t])
        gb = dp_solver.greedy(behave.q_values(t, st.S, st.q, st.b), grid)
        gt = dp_solver.greedy(target.q_values(t, st.S, st.q, st.b), grid)
        pt = eps_probs(gt, ok, eps_t)
        pb = pt if on_policy else eps_probs(gb, ok, eps_b)
        cum = pb.cumsum(axis=1)
        a = np.minimum((rng.random(n)[:, None] > cum).sum(axis=1), len(grid) - 1)
        if not on_policy:
            rho = rho * pt[np.arange(n), a] / pb[np.arange(n), a]
        rhos.append(rho.copy())
        res = {}
        for rew in ("realized", "expected"):
            _, o = step(spec, day, st, grid[a], z[:, t], rew)
            res[rew] = o["reward"]
        st, _ = step(spec, day, st, grid[a], z[:, t])
        for rew in tot:
            tot[rew] += rho * res[rew]
            wsum_terms[rew].append(res[rew])
    out = {}
    R = np.stack(rhos, axis=1)
    for rew in ("realized", "expected"):
        tag = "" if rew == "realized" else "+martingale_cv"
        out["is" + tag] = float(tot[rew].mean())
        terms = np.stack(wsum_terms[rew], axis=1)
        out["wis" + tag] = float((R * terms).sum(axis=0).__truediv__(R.sum(axis=0)).sum())
    out["ess_final"] = float(R[:, -1].sum() ** 2 / (R[:, -1] ** 2).sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = SEEDS[:2] if args.quick else SEEDS
    n_rep = 10 if args.quick else 40
    n_ep = 256
    OUT.mkdir(parents=True, exist_ok=True)
    val_rows, diff_rows, ope_rows = [], [], []
    for env, mu in ENVS.items():
        spec, day = make(GAMMA, mu)
        dp = dp_solver.solve(spec, day, nb=21)
        f = fqi.solve(spec, day, n_samples=20000, degree=4, seed=0)
        pols = {"dp": dp.policy, "fqi": f.policy}
        zt = pseudo_normals(2**16, day.n, 4242)
        truth = {}
        for k, p in pols.items():
            r = np.concatenate([simulate(spec, day, p, zt[i:i + 4096], reward="expected")["reward"]
                                for i in range(0, len(zt), 4096)])
            truth[k], truth[k + "_se"] = float(r.mean()), float(r.std(ddof=1) / np.sqrt(len(r)))
        for s in seeds:
            beta = pilot_beta(spec, day, dp.policy, s)
            for r in range(n_rep):
                rs = s * 100_000 + r
                for meth, (est, secs) in value_estimators(spec, day, dp.policy, n_ep, rs, beta).items():
                    val_rows.append({"env": env, "seed": s, "rep": r, "method": meth, "estimate": est, "seconds": secs})
                for meth, est in diff_estimators(spec, day, dp.policy, baselines.hold, n_ep, rs).items():
                    diff_rows.append({"env": env, "pair": "dp-hold", "seed": s, "rep": r, "method": meth, "estimate": est})
                for meth, est in diff_estimators(spec, day, dp.policy, f.policy, n_ep, rs).items():
                    diff_rows.append({"env": env, "pair": "dp-fqi", "seed": s, "rep": r, "method": meth, "estimate": est})
            print(f"{env} seed {s}: value and difference estimators done", flush=True)
            for r in range(10):
                rs = s * 100_000 + r
                on = off_policy(spec, day, f, dp, 0.3, 0.1, n_ep, rs, on_policy=True)
                off = off_policy(spec, day, f, dp, 0.3, 0.1, n_ep, rs)
                ope_rows.append({"env": env, "seed": s, "rep": r, "on_policy": on["is"],
                                 "on_policy+martingale_cv": on["is+martingale_cv"], **off})
            print(f"{env} seed {s}: off-policy done", flush=True)
        (OUT / f"truth_{env}.json").write_text(json.dumps(truth))
    vdf, ddf, odf = pd.DataFrame(val_rows), pd.DataFrame(diff_rows), pd.DataFrame(ope_rows)
    vdf.to_csv(OUT / "value_estimates.csv", index=False)
    ddf.to_csv(OUT / "difference_estimates.csv", index=False)
    odf.to_csv(OUT / "off_policy_estimates.csv", index=False)
    summarize(vdf, ddf, odf, args.quick, n_ep)


def summarize(vdf: pd.DataFrame, ddf: pd.DataFrame, odf: pd.DataFrame, quick: bool, n_ep: int) -> None:
    lines = ["# E5: variance-reduced policy evaluation", "",
             f"Generated by `experiments/e5_policy_eval.py`{' --quick' if quick else ''}. Each estimate uses {n_ep} "
             "episodes; variance over replications within a seed, then mean +/- std over seeds. Policy: the DP "
             "policy of Phase 4 (Medium risk aversion) in the zero-drift and known-drift GBM environments.", ""]
    acc = {}
    for env in vdf["env"].unique():
        truth = json.loads((OUT / f"truth_{env}.json").read_text())
        v = vdf[vdf["env"] == env]
        per = v.groupby(["method", "seed"]).agg(var=("estimate", "var"), mean=("estimate", "mean"),
                                                 t=("seconds", "mean")).reset_index()
        base = per[per["method"] == "plain"].set_index("seed")
        per["var_ratio"] = per.apply(lambda r, base=base: base.loc[r["seed"], "var"] / r["var"], axis=1)
        per["gain"] = per.apply(lambda r, base=base: base.loc[r["seed"], "var"] * base.loc[r["seed"], "t"] / (r["var"] * r["t"]), axis=1)
        per["bias_z"] = (per["mean"] - truth["dp"]) / np.sqrt(per["var"] / v["rep"].nunique() + truth["dp_se"] ** 2)
        tab = per.groupby("method").agg(var_ratio=("var_ratio", "mean"), var_ratio_std=("var_ratio", "std"),
                                        gain=("gain", "mean"), gain_std=("gain", "std"),
                                        bias_z=("bias_z", "mean")).sort_values("var_ratio")
        lines += [f"## {env}: value of the DP policy (reference {truth['dp']:.3f} USD from 2^16 episodes)", "",
                  "var_ratio: Var(plain) / Var(method) at equal episodes; gain: the same at equal time; "
                  "bias_z: (mean - reference) / standard error of the difference (the reference's own error "
                  "included), averaged over seeds." + (
                      " With zero drift and the martingale control variate the only randomness left is how the "
                      "policy reacts to the price, which is small, hence the very large ratios." if env == "zero_drift"
                      else " With drift the martingale control variate removes the price noise but not the "
                      "randomness of how much the policy buys, so the ratios are smaller than with zero drift."), "",
                  tab.reset_index().to_markdown(index=False, floatfmt=".4g"), ""]
        acc[env] = {"value_var_ratio": tab["var_ratio"].to_dict()}
        d = ddf[ddf["env"] == env]
        dv = d.groupby(["pair", "method", "seed"])["estimate"].var().reset_index()
        b = dv[dv["method"] == "independent"].set_index(["pair", "seed"])["estimate"]
        dv["var_ratio"] = dv.apply(lambda r, b=b: b.loc[(r["pair"], r["seed"])] / r["estimate"], axis=1)
        dt = dv.groupby(["pair", "method"])["var_ratio"].agg(["mean", "std"]).reset_index()
        lines += ["Policy differences, Var(independent) / Var(method):", "", dt.to_markdown(index=False, floatfmt=".4g"), ""]
        acc[env]["difference_var_ratio"] = {f"{r.pair}/{r.method}": r["mean"] for _, r in dt.iterrows()}
        o = odf[odf["env"] == env]
        ref = o["on_policy+martingale_cv"].mean()
        cols = ["on_policy", "on_policy+martingale_cv", "is", "wis", "is+martingale_cv", "wis+martingale_cv"]
        og = pd.DataFrame({c: [o[c].mean() - ref, o.groupby("seed")[c].var().mean()] for c in cols},
                          index=["bias_vs_on_policy_cv", "variance"]).T
        og["var_ratio_vs_on_policy"] = og.loc["on_policy", "variance"] / og["variance"]
        lines += ["Off-policy evaluation of an epsilon-greedy (0.1) DP target from epsilon-greedy (0.3) FQI behaviour "
                  f"episodes, per-decision importance sampling (mean effective sample size at the close "
                  f"{o['ess_final'].mean():.1f} of {n_ep}):", "", og.reset_index(names="estimator").to_markdown(index=False, floatfmt=".4g"), ""]
        acc[env]["off_policy"] = og["var_ratio_vs_on_policy"].to_dict()
        acc[env]["off_policy_ess"] = float(o["ess_final"].mean())
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "acceptance.json").write_text(json.dumps(acc, indent=2, default=float))


if __name__ == "__main__":
    main()
