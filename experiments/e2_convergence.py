"""E2: convergence of RMSE against the number of paths (log-log), with fitted slopes.

Problems: ATM European call and arithmetic Asian call (GBM). Methods: plain MC,
antithetic, control variate, randomized QMC with standard / Brownian-bridge /
PCA construction. For each N in 2^9..2^17 the RMSE against the exact value is
measured over ``n_rep`` replications; the slope of log RMSE on log N is fitted
per seed (5 seeds, mean +/- std). Plain MC should give about -1/2 and RQMC with
a good construction close to -1. Also the MLMC / MLQMC cost against accuracy
curve on Heston.

Outputs ``results/E2/``: ``convergence.csv``, ``slopes.csv``, ``slopes_table.md``,
``convergence_<problem>.png``, ``mlmc_cost.csv``, ``mlmc_cost.png``.

Usage: ``python experiments/e2_convergence.py [--quick]``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mclab.vr import basic, control_variates, qmc  # noqa: E402
from mclab.vr.core import run, split_seeds  # noqa: E402
from mclab.vr.mlmc import HestonMLMC, mlmc, mlqmc  # noqa: E402
from mclab.vr.problems import GBMProblem, HestonProblem  # noqa: E402
from mclab.vr.reference import reference_stderr  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "E2"
SEEDS = [0, 1, 2, 3, 4]
METHODS = {
    "plain_mc": (basic.plain_mc, {}),
    "antithetic": (basic.antithetic, {}),
    "control_variate": (control_variates.control_variate, {}),
    "rqmc_standard": (qmc.qmc, {"construction": "standard"}),
    "rqmc_bridge": (qmc.qmc, {"construction": "brownian_bridge"}),
    "rqmc_pca": (qmc.qmc, {"construction": "pca"}),
}


def convergence(log2ns: list[int], n_rep: int) -> pd.DataFrame:
    probs = [GBMProblem("call_atm", "call", 100.0, m=16), GBMProblem("asian_arith", "asian_arith", 100.0, m=12)]
    rows = []
    for seed in SEEDS:
        for p in probs:
            exact = p.exact
            for name, (fn, opts) in METHODS.items():
                for k in log2ns:
                    n = 2**k
                    errs = [run(fn, p, n, s, **opts).value - exact for s in split_seeds(seed * 1000 + k, n_rep)]
                    rows.append({"seed": seed, "problem": p.name, "method": name, "n": n,
                                 "rmse": float(np.sqrt(np.mean(np.square(errs)))), "ref_stderr": reference_stderr(p)})
            print(f"seed {seed} {p.name} done", flush=True)
    return pd.DataFrame(rows)


def slopes(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (seed, prob, meth), g in df.groupby(["seed", "problem", "method"]):
        b = np.polyfit(np.log(g["n"]), np.log(g["rmse"]), 1)[0]
        out.append({"seed": seed, "problem": prob, "method": meth, "slope": b})
    return pd.DataFrame(out)


def plot(df: pd.DataFrame) -> None:
    for prob, g in df.groupby("problem"):
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for meth, h in g.groupby("method"):
            m = h.groupby("n")["rmse"].mean()
            ax.loglog(m.index, m.values, marker="o", ms=3, label=meth)
        n = np.array(sorted(g["n"].unique()))
        top = g[g["method"] == "plain_mc"].groupby("n")["rmse"].mean().iloc[0]
        ax.loglog(n, top * (n / n[0]) ** -0.5, "k--", lw=0.8, label="slope -1/2")
        ax.loglog(n, top * (n / n[0]) ** -1.0, "k:", lw=0.8, label="slope -1")
        ax.set_xlabel("paths N")
        ax.set_ylabel("RMSE")
        ax.set_title(f"Convergence: {prob} (mean over 5 seeds)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(OUT / f"convergence_{prob}.png", dpi=120)
        plt.close(fig)


def mlmc_cost(eps_list: list[float]) -> pd.DataFrame:
    exact = HestonProblem("h").exact
    rows = []
    for seed in SEEDS:
        for eps in eps_list:
            for name, fn in (("mlmc", mlmc), ("mlqmc", mlqmc)):
                r = fn(HestonMLMC(), eps, seed)
                rows.append({"seed": seed, "method": name, "eps": eps, "cost": r.cost, "error": r.value - exact,
                             "stderr": r.stderr, "levels": len(r.levels)})
        print(f"mlmc seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, g in df.groupby("method"):
        m = g.groupby("eps")["cost"].mean()
        ax.loglog(m.index, m.index**2 * m.values, marker="o", label=name)
    ax.set_xlabel("target RMSE eps")
    ax.set_ylabel("eps^2 x cost (Euler steps)")
    ax.set_title("Heston (Q)MLMC: eps^2 cost vs eps (flat = optimal eps^-2)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "mlmc_cost.png", dpi=120)
    plt.close(fig)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log2ns = list(range(9, 16)) if a.quick else list(range(9, 18))
    n_rep = 16 if a.quick else 40
    df = convergence(log2ns, n_rep)
    df.to_csv(OUT / "convergence.csv", index=False)
    sl = slopes(df)
    sl.to_csv(OUT / "slopes.csv", index=False)
    t = sl.groupby(["problem", "method"])["slope"].agg(["mean", "std"]).round(3)
    (OUT / "slopes_table.md").write_text(
        f"# E2: fitted log-log slope of RMSE vs N\n\nN = 2^{log2ns[0]}..2^{log2ns[-1]}, {n_rep} replications per N, "
        f"mean and std over seeds {SEEDS}. Generated by `experiments/e2_convergence.py`.\n\n" + t.to_markdown() + "\n")
    plot(df)
    eps_list = [0.08, 0.04, 0.02] if a.quick else [0.08, 0.04, 0.02, 0.01]
    mlmc_cost(eps_list).to_csv(OUT / "mlmc_cost.csv", index=False)
    print((OUT / "slopes_table.md").read_text())


if __name__ == "__main__":
    main()
