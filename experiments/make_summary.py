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
    ("E4 variant (rejected): calibration-session shape for rest-of-day horizons", ["E4_shape/summary.md"]),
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
            def f(k, v=v):
                r = v[k]
                reach = (f", {r['seeds_reaching_95pct']}/5 seeds reach 95% (median {r['episodes_to_95pct_median']:.0f}"
                         " episodes)" if r["seeds_reaching_95pct"] else ", no seed reaches 95%")
                return (f"{k} {r['final_stochastic_gap_closed']:.3f} +/- {r['final_stochastic_gap_closed_std']:.3f}"
                        + reach)
            out.append(f"E6 ({env}): REINFORCE, gap closed by the stochastic policy after 19,200 episodes: "
                       + "; ".join(f(k) for k in ("plain", "baseline", "baseline+martingale_cv", "full_vr"))
                       + f". Gradient variance ratio at the initial policy: martingale CV "
                       f"{v['baseline+martingale_cv']['grad_var_ratio_init']:.3g}, full VR "
                       f"{v['full_vr']['grad_var_ratio_init']:.3g}.")
    e3 = RES / "E3" / "combinations.csv"
    if e3.exists():
        d3 = pd.read_csv(e3)
        h = d3[d3["problem"] == "heston_call"].groupby("method")[["gain", "var_ratio"]].mean()
        out.append(f"E3 (Heston call): conditional MC + RQMC gain {h.loc['conditional+rqmc', 'gain']:.0f}x vs "
                   f"conditional MC alone {h.loc['conditional_mc', 'gain']:.0f}x; cross-entropy IS variance ratio "
                   f"{h.loc['importance_ce_all_dims', 'var_ratio']:.3f} with the tilt on all 64 normals vs "
                   f"{h.loc['importance_ce_price_dims', 'var_ratio']:.2f} with the tilt on the price normals only.")
    det = RES / "phase4" / "agreement_detail.csv"
    if det.exists():
        dd = pd.read_csv(det)
        r = dd[(dd["env"] == "drift") & (dd["features"] == "poly4")].mean(numeric_only=True)
        out.append(f"Phase 4 (drift): FQI's action loses at most 1 USD against the DP optimum in {r['within_1.00']:.3f} "
                   f"of grid states (mean loss {r['mean_loss']:.2f} USD), though strict agreement is "
                   f"{r['strict']:.3f}; budget hinge features did not help.")
    e7 = load("E7/acceptance.json")
    if e7:
        a, h = e7["advisor_dp_har"], e7["hold"]
        if "advisor_live" in e7:
            out.append(f"E7, the live app's rule: P&L std ratio {e7['advisor_live']['std_ratio_vs_hold']:.3f} of holding at "
                       f"{e7['advisor_live']['mean_cost']:.2f} USD per ticker-day; the app's earlier per-trade 1 USD rule "
                       f"reached only {e7['advisor_step_rule']['std_ratio_vs_hold']:.3f}.")
        out.append(f"E7: the full plan (DP policy) vs hold on real held-out days: mean P&L {a['mean_pnl']:.1f} vs {h['mean_pnl']:.1f} "
                   f"USD (difference {a['diff_vs_hold']:.1f}, 95% CI [{a['diff_ci_lo']:.1f}, {a['diff_ci_hi']:.1f}]), "
                   f"P&L std ratio {a['std_ratio_vs_hold']:.3f} [{a['std_ratio_ci_lo']:.3f}, "
                   f"{a['std_ratio_ci_hi']:.3f}]. The mean difference reflects the window's negative drift "
                   "(the advisor has no directional view); the risk reduction is what it is built for.")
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
