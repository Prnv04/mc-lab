"""E1: variance-reduction efficiency at equal cost (13 method families x 9 estimators).

For each of 5 master seeds, every (method, problem) pair runs ``n_rep``
independent replications with ``n_paths`` paths; the gain over plain MC is
``(Var_MC t_MC) / (Var t)`` and the RMSE-based gain uses the MSE against the
exact value. Tables report mean +/- std over the 5 seeds.

Outputs ``results/E1/``: ``efficiency.csv`` (long format), ``gain_table.md``,
``rmse_table.md``, ``greeks.csv``/``greeks_table.md``, ``american.csv``, ``config.json``.

Usage: ``python experiments/e1_efficiency.py [--quick] [--n-rep 100] [--log2n 14]``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from mclab.eval.efficiency import gain, measure
from mclab.vr import (
    basic,
    conditional,
    control_variates,
    greeks,
    hermite_cv,
    importance,
    lsmc,
    moment_matching,
    qmc,
)
from mclab.vr import stratified as st
from mclab.vr.greeks_aad import aad
from mclab.vr.mlmc import as_method
from mclab.vr.problems import AmericanPutProblem, GBMProblem, standard_problems
from mclab.vr.reference import reference_stderr

OUT = Path(__file__).resolve().parents[1] / "results" / "E1"
SEEDS = [0, 1, 2, 3, 4]

# name -> (function, options, applicable problems or None for all)
METHODS: dict[str, tuple] = {
    "plain_mc": (basic.plain_mc, {}, None),
    "antithetic": (basic.antithetic, {}, None),
    "control_variate": (control_variates.control_variate, {}, None),
    "importance_ce": (importance.importance, {"how": "ce"}, None),
    "importance_ghs": (importance.importance, {"how": "ghs"}, {"call_atm", "call_otm20", "asian_arith"}),
    "stratified_prop": (st.stratified, {}, None),
    "stratified_neyman": (st.stratified, {"alloc": "neyman"}, None),
    "latin_hypercube": (st.latin_hypercube, {}, None),
    "rqmc_standard": (qmc.qmc, {"construction": "standard"}, None),
    "rqmc_bridge": (qmc.qmc, {"construction": "brownian_bridge"}, None),
    "rqmc_pca": (qmc.qmc, {"construction": "pca"}, None),
    "moment_matching": (moment_matching.moment_matching, {}, None),
    "conditional_mc": (conditional.heston_conditional, {}, {"heston_call"}),
    "hermite_cv": (hermite_cv.hermite_cv, {}, None),
    "hermite_cv_learned": (hermite_cv.hermite_cv, {"learned": True}, None),
    "mlmc": (as_method("mlmc"), {}, {"heston_call"}),
    "mlqmc": (as_method("mlqmc"), {}, {"heston_call"}),
}


def pm(x: pd.Series) -> str:
    x = x.dropna()
    if x.empty:
        return "n/a"
    m, s = x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0
    fmt = (lambda v: f"{v:.3g}") if m < 1000 else (lambda v: f"{v:.3e}")
    return f"{fmt(m)} +/- {fmt(s)}"


def run_e1(n_paths: int, n_rep: int, seeds: list[int]) -> pd.DataFrame:
    rows = []
    problems = standard_problems()
    for seed in seeds:
        for p in problems:
            base = measure("plain_mc", basic.plain_mc, p, n_paths, n_rep, seed)
            for name, (fn, opts, only) in METHODS.items():
                if only is not None and p.name not in only:
                    continue
                t0 = time.perf_counter()
                e = base if name == "plain_mc" else measure(name, fn, p, n_paths, n_rep, seed, **opts)
                d = e.as_dict()
                d.update(seed=seed, gain_var=gain(base, e), gain_mse=gain(base, e, use_mse=True),
                         var_ratio=base.var / e.var if e.var > 0 and base.var > 0 else float("nan"),
                         ref_stderr=reference_stderr(p), exact=p.exact)
                rows.append(d)
                print(f"seed {seed} {p.name:12s} {name:20s} gain {d['gain_var']:10.3g}  "
                      f"({time.perf_counter() - t0:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def run_greeks(n_paths: int, n_rep: int, seeds: list[int]) -> pd.DataFrame:
    probs = {"call": GBMProblem("call", "call", 100.0, m=4), "asian_geo": GBMProblem("asian_geo", "asian_geo", 100.0, m=12),
             "digital": GBMProblem("digital", "digital", 100.0)}
    rows = []
    for seed in seeds:
        for pname, p in probs.items():
            for greek in ("delta", "vega"):
                exact = greeks.exact_greek(p, greek)
                cands = {
                    "fd_independent": (greeks.finite_difference, {"greek": greek, "crn": False}),
                    "fd_crn": (greeks.finite_difference, {"greek": greek, "crn": True}),
                    "likelihood_ratio": (greeks.likelihood_ratio, {"greek": greek}),
                }
                if p.kind != "digital":
                    cands["aad"] = (aad, {"greek": greek})
                    if p.kind in ("call", "put"):
                        cands["pathwise"] = (greeks.pathwise, {"greek": greek})
                base = measure("fd_independent", cands["fd_independent"][0], p, n_paths, n_rep, seed, exact,
                               **cands["fd_independent"][1])
                for name, (fn, opts) in cands.items():
                    e = base if name == "fd_independent" else measure(name, fn, p, n_paths, n_rep, seed, exact, **opts)
                    d = e.as_dict()
                    d.update(seed=seed, problem=pname, greek=greek, exact=exact,
                             gain_vs_fd_independent=gain(base, e))
                    rows.append(d)
    return pd.DataFrame(rows)


def run_american(n_paths: int, n_rep: int, seeds: list[int]) -> pd.DataFrame:
    p = AmericanPutProblem("american_put")
    rows = []
    for seed in seeds:
        base = measure("lsmc", lsmc.lsmc, p, n_paths, n_rep, seed)
        cv = measure("lsmc_euro_cv", lsmc.lsmc, p, n_paths, n_rep, seed, control=True)
        for e in (base, cv):
            d = e.as_dict()
            d.update(seed=seed, exact_american_binomial=p.exact, bermudan_binomial=p.bermudan,
                     bias_vs_bermudan=e.mean - p.bermudan, gain_var=gain(base, e))
            rows.append(d)
    return pd.DataFrame(rows)


def tables(df: pd.DataFrame, g: pd.DataFrame, am: pd.DataFrame, cfg: dict) -> None:
    order = list(METHODS)
    probs = [p.name for p in standard_problems()]
    gain_t = df.pivot_table(index="method", columns="problem", values="gain_var", aggfunc=pm).reindex(order)[probs]
    rmse_t = df.pivot_table(index="method", columns="problem", values="rmse", aggfunc=pm).reindex(order)[probs]
    vr_t = df.pivot_table(index="method", columns="problem", values="var_ratio", aggfunc=pm).reindex(order)[probs]
    head = (f"E1 at equal cost: {cfg['n_paths']:,} paths per estimate, {cfg['n_rep']} replications per seed, "
            f"mean +/- std over seeds {cfg['seeds']}. Generated by `experiments/e1_efficiency.py`.\n\n")
    (OUT / "gain_table.md").write_text(
        "# Efficiency gain over plain MC, (Var_MC t_MC)/(Var t)\n\n" + head
        + "n/a: not applicable, or plain MC saw no events (variance 0).\n\n" + gain_t.fillna("").to_markdown() + "\n")
    (OUT / "variance_ratio_table.md").write_text(
        "# Variance ratio Var_MC / Var at equal paths (statistical efficiency, ignores run time)\n\n" + head
        + "Compare with gain_table.md: the gap is implementation overhead (Python loops, pilots, optimizers).\n\n"
        + vr_t.fillna("").to_markdown() + "\n")
    (OUT / "rmse_table.md").write_text("# RMSE against the exact value\n\n" + head + rmse_t.fillna("").to_markdown() + "\n")
    gt = g.pivot_table(index="method", columns=["problem", "greek"], values="gain_vs_fd_independent", aggfunc=pm)
    (OUT / "greeks_table.md").write_text("# Greeks: gain over independent-draw finite differences\n\n" + head
                                         + gt.fillna("").to_markdown() + "\n")
    at = am.groupby("method").agg(mean=("mean", pm), bias_vs_bermudan=("bias_vs_bermudan", pm),
                                  rmse_vs_american=("rmse", pm), gain=("gain_var", pm))
    (OUT / "american_table.md").write_text(
        f"# American put by LSMC\n\nBinomial references (10,000 steps): American {am['exact_american_binomial'].iloc[0]:.6f}, "
        f"Bermudan with the 50 simulation dates {am['bermudan_binomial'].iloc[0]:.6f}. The gap between them is the "
        "exercise-grid bias; the remaining gap to the Bermudan price is the low bias of the fitted policy.\n\n" + head
        + at.to_markdown() + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="20 replications, 2^13 paths")
    ap.add_argument("--n-rep", type=int, default=100)
    ap.add_argument("--log2n", type=int, default=14)
    a = ap.parse_args()
    n_rep, log2n = (20, 13) if a.quick else (a.n_rep, a.log2n)
    cfg = {"n_paths": 2**log2n, "n_rep": n_rep, "seeds": SEEDS, "quick": a.quick}
    OUT.mkdir(parents=True, exist_ok=True)
    df = run_e1(cfg["n_paths"], n_rep, SEEDS)
    df.to_csv(OUT / "efficiency.csv", index=False)
    g = run_greeks(cfg["n_paths"], n_rep, SEEDS)
    g.to_csv(OUT / "greeks.csv", index=False)
    am = run_american(cfg["n_paths"], max(n_rep // 2, 10), SEEDS)
    am.to_csv(OUT / "american.csv", index=False)
    tables(df, g, am, cfg)
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print((OUT / "gain_table.md").read_text())


if __name__ == "__main__":
    main()
