"""Figures for the course paper (paper/figures/), built only from files in results/.

Usage: python experiments/make_paper_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
COL = {"plain": "#7f7f7f", "baseline": "#1f77b4", "baseline+martingale_cv": "#2ca02c", "full_vr": "#d62728"}
LABEL = {"plain": "plain", "baseline": "LOO baseline", "baseline+martingale_cv": "baseline + martingale CV",
         "full_vr": "+ Sobol + antithetic"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "figure.dpi": 200})


def fig_e6() -> None:
    c = pd.read_csv(RES / "E6" / "learning_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.1))
    for ax, env, title in zip(axes, ("drift", "zero_drift"), ("known drift (buying pays)", "zero drift"), strict=True):
        d = c[c["env"] == env]
        for v in COL:
            g = d[d["variant"] == v].groupby("episodes")["gap_closed_stochastic"].agg(["mean", "std"])
            ax.plot(g.index, g["mean"], color=COL[v], lw=1.3, label=LABEL[v])
            ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=COL[v], alpha=0.15, lw=0)
        ax.axhline(0.95 if env == "drift" else 0.0, color="k", ls="--", lw=0.6)
        ax.set_title(title)
        ax.set_xlabel("training episodes")
        ax.set_ylim((-2, 1.1) if env == "drift" else (-20, 1))
    axes[0].set_ylabel("gap closed")
    axes[0].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "e6_learning.pdf")
    fig.savefig(OUT / "e6_learning.png")
    plt.close(fig)


def fig_e5() -> None:
    v = pd.read_csv(RES / "E5" / "value_estimates.csv")
    per = v.groupby(["env", "seed", "method"])["estimate"].var().rename("var").reset_index()
    base = per[per["method"] == "plain"].set_index(["env", "seed"])["var"]
    per["ratio"] = per.apply(lambda r: base.loc[(r["env"], r["seed"])] / r["var"], axis=1)
    order = ["antithetic", "rqmc", "terminal_cv", "martingale_cv", "martingale_cv+rqmc+antithetic"]
    names = ["antithetic", "RQMC", "terminal CV", "martingale CV", "mart. CV+RQMC+anti."]
    fig, ax = plt.subplots(figsize=(3.25, 2.1))
    w = 0.38
    for k, (env, col) in enumerate((("zero_drift", "#1f77b4"), ("drift", "#d62728"))):
        g = per[per["env"] == env].groupby("method")["ratio"].agg(["mean", "std"]).reindex(order)
        x = np.arange(len(order)) + (k - 0.5) * w
        ax.bar(x, g["mean"], w, color=col, alpha=0.8, label=env.replace("_", " "))
    ax.set_yscale("log")
    ax.set_ylim(1, None)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("Var(plain) / Var(method)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "e5_value_vr.pdf")
    fig.savefig(OUT / "e5_value_vr.png")
    plt.close(fig)


def fig_e7() -> None:
    a = json.loads((RES / "E7" / "acceptance.json").read_text())
    pols = ["advisor_dp_har", "dp_gbm_histvol", "almgren_chriss", "myopic_mc", "twap"]
    names = ["advisor (DP, HAR)", "DP, GBM vol", "Almgren-Chriss*", "myopic MC", "TWAP*"]
    fig, ax = plt.subplots(figsize=(3.25, 1.9))
    y = np.arange(len(pols))[::-1]
    m = np.array([a[p]["std_ratio_vs_hold"] for p in pols])
    lo = np.array([a[p]["std_ratio_ci_lo"] for p in pols])
    hi = np.array([a[p]["std_ratio_ci_hi"] for p in pols])
    ax.errorbar(m, y, xerr=[m - lo, hi - m], fmt="o", color="#1f77b4", ms=4, capsize=2)
    ax.axvline(1.0, color="k", ls="--", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("P&L std / std of holding (95% CI)")
    ax.set_xlim(0, 1.05)
    fig.tight_layout()
    fig.savefig(OUT / "e7_risk.pdf")
    fig.savefig(OUT / "e7_risk.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_e6()
    fig_e5()
    fig_e7()
    print("written to", OUT)
