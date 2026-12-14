"""Write ``results/SUMMARY.md`` from the experiment outputs (nothing is typed in by hand).

Key numbers come from each experiment's JSON/CSV files; the full tables are the
experiments' own Markdown files, included with their headings demoted.
Usage: python experiments/make_summary.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"

SECTIONS = [
    ("E1: variance reduction at equal cost", ["E1/gain_table.md", "E1/american_table.md", "E1/greeks_table.md"]),
    ("E2: convergence", ["E2/slopes_table.md"]),
    ("E3: combinations", ["E3/summary.md"]),
    ("E4: forecast accuracy", ["E4/summary.md"]),
    ("Phase 4: advisor solvers in the GBM environment", ["phase4/summary.md"]),
    ("E5: variance-reduced policy evaluation", ["E5/summary.md"]),
    ("E6: variance-reduced policy-gradient training", ["E6/summary.md"]),
    ("E7: advisor backtest on held-out real days", ["E7/summary.md"]),
]


def load(rel: str):
    p = RES / rel
    if not p.exists():
        return None
    return json.loads(p.read_text()) if p.suffix == ".json" else p.read_text(encoding="utf-8")


def demote(md: str, levels: int = 2) -> str:
    return re.sub(r"^(#+)", lambda m: "#" * min(len(m.group(1)) + levels, 6), md, flags=re.M)


def key_results() -> list[str]:
    out = []
    e1 = RES / "E1" / "efficiency.csv"
    if e1.exists():
        df = pd.read_csv(e1)
        g = df.groupby(["problem", "method"])["gain_var"].mean().sort_values(ascending=False)
        top = [f"{m} on {p} {v:.0f}x" for (p, m), v in g.head(4).items()]
        out.append("E1: largest equal-cost gains over plain MC: " + "; ".join(top) + ".")
    e4 = load("E4/acceptance.json")
    if e4:
        out.append("E4: 80% coverage of the best model per horizon: " + ", ".join(
            f"{h} {v['best_model']} {v['cov80']:.3f}" for h, v in e4.items() if isinstance(v, dict) and "cov80" in v)
            + " (target 0.75-0.85).")
    p4 = load("phase4/acceptance.json")
    if p4:
        z, d = p4["zero_drift"], p4["drift"]
        out.append(f"Phase 4: share of the hold-to-DP gap closed (zero drift / known drift): DQN "
                   f"{z['dqn_gap_closed']:.3f} / {d['dqn_gap_closed']:.3f}, PPO {z['ppo_gap_closed']:.3f} / "
                   f"{d['ppo_gap_closed']:.3f}; FQI agrees with DP on {z['fqi_agreement_strict']:.3f} / "
                   f"{d['fqi_agreement_strict']:.3f} of grid states; budget violations "
                   f"{z['budget_violations'] + d['budget_violations']}.")
    e5 = load("E5/acceptance.json")
    if e5:
        for env, v in e5.items():
            r = v["value_var_ratio"]
            out.append(f"E5 ({env}): variance ratio of policy-value estimates vs plain MC: antithetic "
                       f"{r.get('antithetic', float('nan')):.3g}, RQMC {r.get('rqmc', float('nan')):.3g}, martingale "
                       f"control variate {r.get('martingale_cv', float('nan')):.3g}; off-policy IS effective "
                       f"sample size {v['off_policy_ess']:.1f} of 256.")
    e6 = load("E6/acceptance.json")
    if e6:
        for env, v in e6.items():
            out.append(f"E6 ({env}): final gap closed plain {v['plain']['final_gap_closed']:.3f} vs full VR "
                       f"{v['full_vr']['final_gap_closed']:.3f}; gradient variance ratio (common policy) "
                       f"{v['full_vr']['grad_var_ratio_common_mid']:.3g}.")
    e7 = load("E7/acceptance.json")
    if e7:
        a, h = e7["advisor_dp_har"], e7["hold"]
        out.append(f"E7: advisor vs hold on real held-out days: mean P&L {a['mean_pnl']:.1f} vs {h['mean_pnl']:.1f} "
                   f"USD (difference {a['diff_vs_hold']:.1f}, 95% CI [{a['diff_ci_lo']:.1f}, {a['diff_ci_hi']:.1f}]), "
                   f"P&L std ratio {a['std_ratio_vs_hold']:.3f} [{a['std_ratio_ci_lo']:.3f}, "
                   f"{a['std_ratio_ci_hi']:.3f}].")
    return out


def main() -> None:
    lines = ["# MonteCarlo Lab: results summary", "",
             "Written by `experiments/make_summary.py` from the files in `results/`. Every number comes from an "
             "experiment script; numerical (simulation) error and model error are reported separately in each "
             "section. Experiments use 5 seeds (mean +/- std) unless a section says otherwise.", "",
             "## Key results", ""]
    lines += [f"- {k}" for k in key_results()] + [""]
    for title, files in SECTIONS:
        parts = [load(f) for f in files]
        parts = [p for p in parts if p]
        if not parts:
            lines += [f"## {title}", "", "Not run yet.", ""]
            continue
        lines += [f"## {title}", ""] + [demote(p) for p in parts] + [""]
    (RES / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
