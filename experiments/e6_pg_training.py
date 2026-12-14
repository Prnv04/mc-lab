"""E6: variance-reduced policy-gradient training (REINFORCE) in the advisor MDP.

Policy: a small MLP on the 11 observation features with a softmax over the
feasible actions of the 21-level grid (infeasible actions are masked out, so
constraints hold during training too). Gradient estimator per batch of ``B``
episodes: ``mean_i sum_t grad log pi(a_it | s_it) (G_it - b_t)`` with reward-to-go
``G``. Variants (each adds to the previous one):

- ``plain``: realized rewards, no baseline, pseudo-random shocks and action draws;
- ``baseline``: leave-one-out batch-mean baseline ``b_t`` of the reward-to-go
  (a control variate: it has mean zero against the score, so it keeps the
  gradient unbiased);
- ``baseline+martingale_cv``: rewards with the realized P&L replaced by its
  conditional mean (zero-mean martingale control, same expected return);
- ``full_vr``: also randomized QMC (scrambled Sobol over the 78 price shocks and
  78 action uniforms) with antithetic pairs.

Measured: gradient variance (trace of the covariance of the flattened gradient)
at the initial and at a mid-training policy, learning curves (greedy policy
value on 4,096 common paths), and episodes to 95% of the gap between holding and
the DP policy. 5 seeds. Writes ``results/E6/``.
Usage: python experiments/e6_pg_training.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).parent))
from phase4_advisor import make  # noqa: E402

from mclab.config import path  # noqa: E402
from mclab.mc.rng import generator, sobol_normals  # noqa: E402
from mclab.rl import baselines, dp_solver  # noqa: E402
from mclab.rl.env import State, action_grid, feasible, obs_vector, simulate, step  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
VARIANTS = ["plain", "baseline", "baseline+martingale_cv", "full_vr"]
GAMMA = json.loads((path("results") / "phase4" / "acceptance.json").read_text())["gamma"]["medium"]
ENVS = {"zero_drift": 0.0, "drift": 0.004}
OUT = path("results") / "E6"
BATCH = 64
HOLD_BIAS = 3.0
LR = 1e-3
WORKERS = 3  # the machine has 7.6 GB of RAM; each worker holds torch


class Net(torch.nn.Module):
    def __init__(self, n_act: int) -> None:
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(11, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64),
                                     torch.nn.Tanh(), torch.nn.Linear(64, n_act))
        torch.nn.init.zeros_(self.f[-1].weight)
        torch.nn.init.zeros_(self.f[-1].bias)
        with torch.no_grad():
            self.f[-1].bias[0] = HOLD_BIAS  # action 0 is HOLD: start from "hold unless" (p_hold = 0.5)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self.f(x).masked_fill(~mask, -1e9), dim=-1)


def shocks(variant: str, n: int, d: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Price normals ``(n, d)`` and action uniforms ``(n, d)``."""
    if variant == "full_vr":
        z = sobol_normals(n // 2, 2 * d, seed)
        zp, za = z[:, :d], z[:, d:]
        return np.concatenate([zp, -zp]), np.concatenate([ndtr(za), 1.0 - ndtr(za)])
    g = generator(seed)
    return g.standard_normal((n, d)), g.random((n, d))


def rollout(net: Net, spec, day, variant: str, seed: int, grid: np.ndarray):
    """Batch of episodes; returns observations, masks, actions and rewards, all ``(T, B, ...)``."""
    z, u = shocks(variant, BATCH, day.n, seed)
    st = State.start(spec, day, BATCH)
    rew = "realized" if variant in ("plain", "baseline") else "expected"
    Ob, M, A, R = [], [], [], []
    for t in range(day.n):
        o = obs_vector(spec, day, st, st.rv)
        m = feasible(spec, grid, st.q, st.b, st.S, day.volume[t])
        with torch.no_grad():
            p = net(torch.from_numpy(o), torch.from_numpy(m)).exp().numpy()
        a = np.minimum((u[:, t][:, None] > p.cumsum(axis=1)).sum(axis=1), len(grid) - 1)
        a = np.where(m[np.arange(BATCH), a], a, p.argmax(axis=1))  # guard against rounding at the cdf edge
        st, out = step(spec, day, st, grid[a], z[:, t], rew)
        Ob.append(o)
        M.append(m)
        A.append(a)
        R.append(out["reward"])
    return np.stack(Ob), np.stack(M), np.stack(A), np.stack(R)


def grad_estimate(net: Net, spec, day, variant: str, seed: int, grid: np.ndarray, scale: float) -> list[torch.Tensor]:
    Ob, M, A, R = rollout(net, spec, day, variant, seed, grid)
    G = np.flip(np.cumsum(np.flip(R, 0), 0), 0) * scale  # reward-to-go, (T, B)
    if variant != "plain":
        G = G - (G.sum(axis=1, keepdims=True) - G) / (BATCH - 1)  # leave-one-out baseline
    logp = net(torch.from_numpy(Ob.reshape(-1, 11)), torch.from_numpy(M.reshape(-1, len(grid))))
    lp = logp.gather(1, torch.from_numpy(A.reshape(-1, 1))).view(A.shape)
    loss = -(lp * torch.from_numpy(G.copy()).float()).sum(dim=0).mean()
    net.zero_grad()
    loss.backward()
    return [p.grad.detach().clone() for p in net.parameters()]


def greedy_value(net: Net, spec, day, z: np.ndarray, grid: np.ndarray) -> float:
    def pol(st, sp, d):
        o = obs_vector(sp, d, st, st.rv)
        m = feasible(sp, grid, st.q, st.b, st.S, d.volume[st.t])
        with torch.no_grad():
            return grid[net(torch.from_numpy(o), torch.from_numpy(m)).argmax(dim=1).numpy()]
    return float(simulate(spec, day, pol, z, reward="expected")["reward"].mean())


def stochastic_value(net: Net, spec, day, z: np.ndarray, grid: np.ndarray, seed: int = 778) -> float:
    """Value of the stochastic policy itself (the objective REINFORCE optimizes), common action uniforms."""
    u = generator(seed).random(z.shape)

    def pol(st, sp, d):
        o = obs_vector(sp, d, st, st.rv)
        m = feasible(sp, grid, st.q, st.b, st.S, d.volume[st.t])
        with torch.no_grad():
            p = net(torch.from_numpy(o), torch.from_numpy(m)).exp().numpy()
        a = np.minimum((u[:, st.t][:, None] > p.cumsum(axis=1)).sum(axis=1), len(grid) - 1)
        return grid[np.where(m[np.arange(len(a)), a], a, p.argmax(axis=1))]
    return float(simulate(spec, day, pol, z, reward="expected")["reward"].mean())


def grad_variance(net: Net, spec, day, variant: str, grid: np.ndarray, scale: float, n: int, seed: int) -> float:
    gs = []
    for k in range(n):
        g = grad_estimate(net, spec, day, variant, seed * 10_000 + k, grid, scale)
        gs.append(torch.cat([x.ravel() for x in g]).numpy())
    return float(np.var(np.stack(gs), axis=0, ddof=1).sum())


def train(job: tuple) -> dict:
    env, mu, variant, seed, n_updates, eval_every, n_gvar = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    spec, day = make(GAMMA, mu)
    grid = action_grid(spec)
    ref = json.loads((OUT / f"ref_{env}.json").read_text())
    scale = 1.0 / max(abs(ref["hold"]), 1.0)
    z_eval = generator(777).standard_normal((4096, day.n))
    net = Net(len(grid))
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    curve, gvar = [], {}
    gvar["init"] = grad_variance(net, spec, day, variant, grid, scale, n_gvar, seed + 50)
    t0 = time.time()
    for k in range(n_updates + 1):
        if k % eval_every == 0:
            v = greedy_value(net, spec, day, z_eval, grid)
            vs = stochastic_value(net, spec, day, z_eval, grid)
            gap = ref["dp"] - ref["hold"]
            curve.append({"env": env, "variant": variant, "seed": seed, "update": k, "episodes": k * BATCH,
                          "value": v, "gap_closed": (v - ref["hold"]) / gap, "value_stochastic": vs,
                          "gap_closed_stochastic": (vs - ref["hold"]) / gap, "seconds": time.time() - t0})
        if k == n_updates // 3:
            gvar["mid"] = grad_variance(net, spec, day, variant, grid, scale, n_gvar, seed + 60)
            torch.save(net.state_dict(), OUT / f"mid_{env}_{variant}_{seed}.pt")
        if k < n_updates:
            grads = grad_estimate(net, spec, day, variant, seed * 1_000_000 + k, grid, scale)
            for p, g in zip(net.parameters(), grads, strict=True):
                p.grad = g
            opt.step()
    return {"curve": curve, "gvar": {"env": env, "variant": variant, "seed": seed, **gvar}}


def cross_variance(env: str, mu: float, n_gvar: int) -> list[dict]:
    """Gradient variance of every variant at the same mid-training policy (plain run, seed 0)."""
    torch.set_num_threads(1)
    spec, day = make(GAMMA, mu)
    grid = action_grid(spec)
    ref = json.loads((OUT / f"ref_{env}.json").read_text())
    scale = 1.0 / max(abs(ref["hold"]), 1.0)
    net = Net(len(grid))
    net.load_state_dict(torch.load(OUT / f"mid_{env}_plain_0.pt"))
    return [{"env": env, "variant": v, "gvar_common_mid": grad_variance(net, spec, day, v, grid, scale, n_gvar, 99)}
            for v in VARIANTS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--updates", type=int, default=None)
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--n-seeds", type=int, default=None)
    args = ap.parse_args()
    seeds = SEEDS[:2] if args.quick else SEEDS
    if args.n_seeds:
        seeds = SEEDS[: args.n_seeds]
    n_updates = args.updates or (30 if args.quick else 300)
    variants = args.variants or VARIANTS
    eval_every = 10
    n_gvar = 20 if args.quick else 100
    OUT.mkdir(parents=True, exist_ok=True)
    for env, mu in ENVS.items():
        spec, day = make(GAMMA, mu)
        sol = dp_solver.solve(spec, day, nb=21)
        z = generator(777).standard_normal((4096, day.n))
        ref = {k: float(simulate(spec, day, p, z, reward="expected")["reward"].mean())
               for k, p in (("dp", sol.policy), ("hold", baselines.hold))}
        (OUT / f"ref_{env}.json").write_text(json.dumps(ref))
    jobs = [(env, mu, v, s, n_updates, eval_every, n_gvar) for env, mu in ENVS.items() for v in variants for s in seeds]
    curves, gvars = [], []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(train, jobs):
            curves += res["curve"]
            gvars.append(res["gvar"])
            g = res["gvar"]
            print(f"{g['env']} {g['variant']} seed {g['seed']}: final gap closed {res['curve'][-1]['gap_closed']:.3f}",
                  flush=True)
        common = [r for rows in pool.map(cross_variance, list(ENVS), list(ENVS.values()), [n_gvar] * len(ENVS))
                  for r in rows]
    cdf, gdf, mdf = pd.DataFrame(curves), pd.DataFrame(gvars), pd.DataFrame(common)
    cdf.to_csv(OUT / "learning_curves.csv", index=False)
    gdf.to_csv(OUT / "gradient_variance.csv", index=False)
    mdf.to_csv(OUT / "gradient_variance_common.csv", index=False)
    summarize(cdf, gdf, mdf, args.quick, n_gvar)
    for f in OUT.glob("mid_*.pt"):
        f.unlink()


def summarize(cdf: pd.DataFrame, gdf: pd.DataFrame, mdf: pd.DataFrame, quick: bool, n_gvar: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lines = ["# E6: variance-reduced policy-gradient training", "",
             f"Generated by `experiments/e6_pg_training.py`{' --quick' if quick else ''}. REINFORCE, batch "
             f"{BATCH} episodes per update, Adam {LR}, 5 seeds (mean +/- std). Gradient variance from {n_gvar} "
             "independent gradient estimates. gap_closed = (V - V_hold) / (V_dp - V_hold): of the stochastic policy "
             "(the objective REINFORCE optimizes; used for episodes to 95%) and of its greedy version. With zero "
             "drift the whole gap is about 1.75 USD per episode while exploring trades cost more, so the stochastic "
             "policy starts far below HOLD there and its greedy version can be erratic.", ""]
    acc = {}
    fig, axes = plt.subplots(1, len(cdf["env"].unique()), figsize=(11, 4))
    for ax, env in zip(np.atleast_1d(axes), cdf["env"].unique(), strict=True):
        c = cdf[cdf["env"] == env]
        last = c[c["update"] == c["update"].max()]
        first95 = (c[c["gap_closed_stochastic"] >= 0.95].groupby(["variant", "seed"])["episodes"].min()
                   .reindex(pd.MultiIndex.from_product([VARIANTS, sorted(c["seed"].unique())])))
        g = gdf[gdf["env"] == env].set_index(["variant", "seed"])
        base_init = g.loc["plain", "init"].mean()
        base_mid = g.loc["plain", "mid"].mean()
        m = mdf[mdf["env"] == env].set_index("variant")["gvar_common_mid"]
        rows = []
        for v in VARIANTS:
            lv = last[last["variant"] == v]
            e95 = first95.loc[v]
            rows.append({"variant": v, "final_gap_closed": lv["gap_closed"].mean(),
                         "final_gap_closed_std": lv["gap_closed"].std(),
                         "final_stochastic_gap_closed": lv["gap_closed_stochastic"].mean(),
                         "final_stochastic_gap_closed_std": lv["gap_closed_stochastic"].std(),
                         "seeds_reaching_95pct": int(e95.notna().sum()),
                         "episodes_to_95pct_median": float(e95.median()) if e95.notna().any() else np.nan,
                         "grad_var_ratio_init": base_init / g.loc[v, "init"].mean(),
                         "grad_var_ratio_own_mid": base_mid / g.loc[v, "mid"].mean(),
                         "grad_var_ratio_common_mid": m["plain"] / m[v]})
            mean_curve = c[c["variant"] == v].groupby("episodes")["gap_closed_stochastic"].agg(["mean", "std"])
            ax.plot(mean_curve.index, mean_curve["mean"], label=v)
            ax.fill_between(mean_curve.index, mean_curve["mean"] - mean_curve["std"],
                            mean_curve["mean"] + mean_curve["std"], alpha=0.15)
        ax.axhline(0.95, color="grey", lw=0.8, ls="--")
        ax.set_title(env)
        ax.set_xlabel("episodes")
        ax.set_ylabel("gap closed (stochastic policy)")
        ax.set_ylim(-20.0, 1.1) if env == "zero_drift" else ax.set_ylim(-2.0, 1.1)
        tab = pd.DataFrame(rows)
        lines += [f"## {env}", "", "grad_var_ratio: Var(plain) / Var(variant) of the gradient estimate (init: at the "
                  "initial policy; own_mid: each run's own policy after a third of training; common_mid: all "
                  "variants at the same plain-run policy).", "", tab.to_markdown(index=False, floatfmt=".4g"), ""]
        acc[env] = tab.set_index("variant").to_dict(orient="index")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves.png", dpi=120)
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "acceptance.json").write_text(json.dumps(acc, indent=2, default=float))


if __name__ == "__main__":
    main()
