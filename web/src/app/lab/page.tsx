"use client";

import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { get, LabRow, postStream } from "@/lib/api";
import { EChart } from "@/components/echart";
import { useMarket } from "@/components/market-context";
import { Card, ErrorNote, PageHead, Skeleton } from "@/components/ui";

const COLORS = ["#e6edf3", "#9db2ff", "#4ade80", "#f472b6", "#38bdf8", "#fb923c", "#2dd4bf", "#a3e635"]; // gold is kept for the exact value

const PROBLEMS: Record<string, string> = {
  call_atm: "European call, at the money (GBM)",
  call_otm20: "European call, 20% out of the money",
  digital: "Digital call",
  asian_arith: "Arithmetic Asian call (path dependent)",
  barrier_do: "Down-and-out barrier call",
  heston_call: "European call under Heston (stochastic volatility)",
  tail_1d: "Probability of a 1-day crash (rare event)",
  tail_10d: "Probability of a 10-day crash (rare event)",
  tail_rare: "Very rare crash probability",
};

const METHODS: Record<string, { name: string; idea: string; formula: string; fails: string }> = {
  plain_mc: { name: "Plain Monte Carlo", idea: "Average the payoff over independent simulated paths.", formula: "error ~ sigma / sqrt(N)", fails: "Never wrong, just slow: 100x more paths for 10x less error." },
  antithetic: { name: "Antithetic pairs", idea: "Use each random draw z together with -z; errors in a pair partly cancel.", formula: "Var halves or better when the payoff is monotone in z", fails: "Little gain for symmetric payoffs (straddles) or rare events." },
  control_variate: { name: "Control variate", idea: "Simulate a related quantity with a known answer and correct by how far it missed.", formula: "Y - beta (X - E[X]), beta = Cov(X,Y)/Var(X)", fails: "Only as good as the correlation; weak for tails far from the control." },
  importance_ce: { name: "Importance sampling (cross-entropy)", idea: "Shift the draws toward the region that matters and reweight by the likelihood ratio.", formula: "E[f(Z)] = E[f(Z+theta) w(Z+theta)], theta fitted by cross-entropy", fails: "Can be far worse than plain MC when the tilt is fitted in many dimensions (Heston)." },
  importance_ghs: { name: "Importance sampling (GHS)", idea: "Shift the draws to the most likely path to the payoff region.", formula: "theta = argmax log f(z) - |z|^2 / 2", fails: "Payoffs with several important regions." },
  stratified_prop: { name: "Stratified sampling", idea: "Split the first draw's range into equal-probability strata and sample each.", formula: "removes between-strata variance", fails: "Helps only through the stratified direction." },
  stratified_neyman: { name: "Stratified (Neyman allocation)", idea: "Stratify, then put more paths where the payoff varies most.", formula: "n_k ~ p_k sigma_k", fails: "Needs a pilot run; little gain if variance is spread evenly." },
  latin_hypercube: { name: "Latin hypercube", idea: "Stratify every dimension at once by random permutations.", formula: "removes the additive part of the variance", fails: "Interaction-heavy payoffs (barriers, tails)." },
  rqmc_standard: { name: "Randomized QMC (Sobol)", idea: "Low-discrepancy points fill the space evenly; random scrambling gives error bars.", formula: "error ~ (log N)^d / N for smooth payoffs", fails: "High effective dimension or discontinuous payoffs." },
  rqmc_bridge: { name: "RQMC + Brownian bridge", idea: "Sobol points with the path built coarse-to-fine, so the best coordinates set the big moves.", formula: "lower effective dimension", fails: "Rare events and kinks." },
  rqmc_pca: { name: "RQMC + PCA", idea: "Sobol points along the principal components of the path.", formula: "lowest effective dimension for GBM paths", fails: "Same as RQMC; costs an eigen-decomposition." },
  moment_matching: { name: "Moment matching", idea: "Rescale the draws so their sample mean and variance are exact.", formula: "z <- (z - mean) / sd", fails: "Small, biased in finite samples." },
  conditional_mc: { name: "Conditional Monte Carlo", idea: "Simulate the volatility path, then price the rest exactly (Black-Scholes given the variance).", formula: "E[f] = E[ E[f | V] ]", fails: "Needs a model with a closed-form inner step." },
  hermite_cv: { name: "Hermite control variates", idea: "Use polynomials of the draws (known means) as many control variates.", formula: "regression on He_k(z)", fails: "Overfits with few paths; little gain in high dimension." },
  hermite_cv_learned: { name: "Hermite CV (learned)", idea: "As above, with coefficients learned on a separate pilot run.", formula: "no in-sample bias", fails: "Pilot cost." },
  mlmc: { name: "Multilevel Monte Carlo", idea: "Many cheap coarse-step paths plus few fine-step corrections.", formula: "E[P_L] = E[P_0] + sum E[P_l - P_(l-1)]", fails: "Judged on accuracy targets, not fixed paths; slow at equal paths." },
  mlqmc: { name: "Multilevel QMC", idea: "MLMC with Sobol points on every level.", formula: "MLMC + RQMC", fails: "Same as MLMC." },
};

const label = (m: string) => METHODS[m]?.name ?? m;

export default function LabPage() {
  const { apiDown } = useMarket();
  const [options, setOptions] = useState<Record<string, string[]> | null>(null);
  const [problem, setProblem] = useState("asian_arith");
  const [chosen, setChosen] = useState<string[]>(["antithetic", "control_variate", "rqmc_pca"]);
  const [nPaths, setNPaths] = useState(4096);
  const [nRep, setNRep] = useState(30);
  const [rows, setRows] = useState<LabRow[]>([]);
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (apiDown) return;
    get<Record<string, string[]>>("/lab/options").then((o) => { setOptions(o); setErr(null); }).catch((e) => setErr(String(e.message ?? e)));
  }, [apiDown]);

  const avail = options?.[problem]?.filter((m) => m !== "plain_mc") ?? [];
  useEffect(() => {
    if (options) setChosen((c) => c.filter((m) => avail.includes(m))); // before the list arrives, keep the defaults
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [problem, options]);

  const race = async () => {
    setRows([]);
    setErr(null);
    setRunning(true);
    try {
      await postStream<LabRow>("/lab/run", { problem, methods: chosen, n_paths: nPaths, n_rep: nRep, seed: Date.now() % 100000 }, (r) =>
        setRows((old) => [...old, r]));
    } catch (e) {
      setErr(String((e as Error).message ?? e));
    } finally {
      setRunning(false);
    }
  };

  const last = rows[rows.length - 1];
  const names = useMemo(() => rows[0]?.methods.map((m) => m.method) ?? [], [rows]);

  const conv = useMemo<EChartsOption | null>(() => {
    if (!rows.length) return null;
    const series: NonNullable<EChartsOption["series"]> = [];
    names.forEach((m, k) => {
      const c = COLORS[k % COLORS.length];
      const pts = rows.map((r) => r.methods.find((x) => x.method === m)!);
      const lo = pts.map((p) => (p.stderr != null ? p.mean - 1.96 * p.stderr : p.mean));
      const w = pts.map((p) => (p.stderr != null ? 2 * 1.96 * p.stderr : 0));
      series.push({ name: label(m), type: "line", data: pts.map((p) => p.mean), symbol: "none", lineStyle: { color: c, width: 2 }, itemStyle: { color: c } });
      series.push({ name: m + " band", type: "line", stack: m, data: lo, lineStyle: { opacity: 0 }, symbol: "none", tooltip: { show: false } });
      series.push({ name: m + " band", type: "line", stack: m, data: w, lineStyle: { opacity: 0 }, symbol: "none", areaStyle: { color: c, opacity: 0.12 }, tooltip: { show: false } });
    });
    if (last?.exact != null)
      series.push({ name: "Exact value", type: "line", data: rows.map(() => last.exact), symbol: "none", itemStyle: { color: "#fbbf24" }, lineStyle: { color: "#fbbf24", type: "dashed", width: 1 } });
    return {
      legend: { data: [...names.map(label), ...(last?.exact != null ? ["Exact value"] : [])] },
      xAxis: { type: "category", name: "replications", nameLocation: "middle", nameGap: 24, data: rows.map((r) => r.replication) },
      yAxis: { type: "value", scale: true },
      tooltip: { trigger: "axis", valueFormatter: (v) => Number(v).toPrecision(6) },
      series,
    };
  }, [rows, names, last]);

  const spread = useMemo<EChartsOption | null>(() => {
    if (rows.length < 3) return null;
    const vals: Record<string, number[]> = {};
    for (const r of rows) for (const m of r.methods) (vals[m.method] ??= []).push(m.last);
    const all = Object.values(vals).flat();
    const lo = Math.min(...all);
    const hi = Math.max(...all);
    const nb = 30;
    const step = (hi - lo) / nb || 1;
    const mids = Array.from({ length: nb }, (_, i) => lo + (i + 0.5) * step);
    return {
      legend: { data: Object.keys(vals).map(label) },
      xAxis: { type: "category", data: mids.map((m) => m.toPrecision(5)), axisLabel: { interval: 5 } },
      yAxis: { type: "value", name: "replications", nameLocation: "middle", nameGap: 34 },
      series: Object.entries(vals).map(([m, v], k) => {
        const counts = new Array(nb).fill(0);
        v.forEach((x) => counts[Math.min(nb - 1, Math.floor((x - lo) / step))]++);
        return { name: label(m), type: "bar", data: counts, itemStyle: { color: COLORS[names.indexOf(m) % COLORS.length], opacity: 0.75 }, barGap: "-100%" };
      }),
    };
  }, [rows, names]);

  return (
    <div className="space-y-5">
      <PageHead title="Variance-reduction lab">
          Every method gets the same number of paths per replication. Narrower bands mean less simulation error; the
          gain column also charges each method for its compute time, so a method has to be cheaper to run, not just
          less noisy, to win.
      </PageHead>
      {err && <ErrorNote text={err} />}

      <Card title="Set up a race">
        <div className="grid gap-4 md:grid-cols-[1fr_2fr]">
          <div className="space-y-3 text-sm">
            <label className="block">
              <span className="mb-1 block text-xs text-muted">Payoff</span>
              <select value={problem} onChange={(e) => setProblem(e.target.value)} className="field">
                {Object.keys(options ?? PROBLEMS).map((p) => <option key={p} value={p}>{PROBLEMS[p] ?? p}</option>)}
              </select>
            </label>
            <div className="grid grid-cols-2 gap-3">
              <label className="block">
                <span className="mb-1 block text-xs text-muted">Paths per replication</span>
                <select value={nPaths} onChange={(e) => setNPaths(+e.target.value)} className="field num">
                  {[1024, 4096, 16384].map((n) => <option key={n} value={n}>{n.toLocaleString()}</option>)}
                </select>
              </label>
              <label className="block">
                <span className="mb-1 block text-xs text-muted">Replications</span>
                <select value={nRep} onChange={(e) => setNRep(+e.target.value)} className="field num">
                  {[10, 30, 60].map((n) => <option key={n} value={n}>{n}</option>)}
                </select>
              </label>
            </div>
            <button onClick={race} disabled={running || !chosen.length} className="btn btn-primary w-full">
              {running ? `Racing... ${rows.length} of ${nRep}` : "Start the race"}
            </button>
            <p className="text-xs text-muted">Plain Monte Carlo always runs as the baseline.</p>
          </div>
          <fieldset>
            <legend className="mb-2 text-xs text-muted">Methods</legend>
            <div className="grid gap-1.5 sm:grid-cols-2">
              {avail.map((m) => (
                <label key={m} className="flex cursor-pointer items-center gap-2 rounded-md px-2 py-1 text-sm hover:bg-surface-2">
                  <input type="checkbox" checked={chosen.includes(m)} onChange={(e) => setChosen((c) => (e.target.checked ? [...c, m] : c.filter((x) => x !== m)))} />
                  {METHODS[m]?.name ?? m}
                </label>
              ))}
              {!options && <Skeleton className="h-24 sm:col-span-2" />}
            </div>
          </fieldset>
        </div>
      </Card>

      {conv && (
        <div className="grid gap-5 lg:grid-cols-[3fr_2fr]">
          <Card title="Running estimate with 95% band" info="Mean of the replications so far for each method, with +/- 1.96 standard errors. The dashed line is the exact (or high-precision reference) answer.">
            <EChart option={conv} height={340} label="Convergence of each method's running estimate with 95 percent bands" />
          </Card>
          <Card title="Spread of single-replication estimates" info="Each replication's estimate; a narrow spike means low variance.">
            {spread ? <EChart option={spread} height={340} label="Histogram of single-replication estimates per method" /> : <Skeleton className="h-[340px]" />}
          </Card>
        </div>
      )}

      {last && (
        <Card title="Efficiency" info="var ratio: Var(plain) / Var(method) at equal paths. Gain: the same, also dividing by compute time: (Var t) of plain / (Var t) of the method.">
          <div className="overflow-x-auto">
            <table className="num w-full text-sm [&_td]:pr-4 [&_td]:whitespace-nowrap [&_th]:pr-4">
              <thead className="text-xs text-muted">
                <tr className="border-b border-border text-left">
                  <th className="py-2 font-normal">Method</th>
                  <th className="font-normal">Estimate</th>
                  <th className="font-normal">Std error</th>
                  <th className="font-normal">Var ratio</th>
                  <th className="font-normal">Gain (time-adjusted)</th>
                  <th className="font-normal">Seconds</th>
                </tr>
              </thead>
              <tbody>
                {[...last.methods].sort((a, b) => (b.gain ?? 0) - (a.gain ?? 0)).map((m) => (
                  <tr key={m.method} className="border-b border-border/50">
                    <td className="py-1.5 font-sans">{METHODS[m.method]?.name ?? m.method}</td>
                    <td>{m.mean.toPrecision(6)}</td>
                    <td>{m.stderr != null ? m.stderr.toExponential(2) : "-"}</td>
                    <td>{m.var_ratio != null ? fmtx(m.var_ratio) : "-"}</td>
                    <td className={m.method === "plain_mc" ? "" : m.gain != null && m.gain > 1 ? "text-up-soft" : m.gain != null ? "text-down-soft" : ""}>{m.gain != null ? fmtx(m.gain) : "-"}</td>
                    <td>{m.seconds.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-xs text-muted">
            {last.replication} replications of {last.n_paths.toLocaleString()} paths. These are live, single-run numbers on this machine;
            the 5-seed results are in results/E1 and results/E3.
          </p>
        </Card>
      )}

      <section className="grid gap-x-10 gap-y-8 pt-6 md:grid-cols-2 lg:grid-cols-3" aria-label="How each method works">
        {["plain_mc", ...chosen].map((m) => METHODS[m] && (
          <div key={m} className="border-t border-line pt-4 text-sm">
            <h3 className="mb-1 text-base font-semibold">{METHODS[m].name}</h3>
            <p className="text-muted">{METHODS[m].idea}</p>
            <p className="num mt-2 text-xs text-accent">{METHODS[m].formula}</p>
            <p className="mt-2 text-xs text-muted"><span className="text-down-soft">When it fails:</span> {METHODS[m].fails}</p>
          </div>
        ))}
      </section>
    </div>
  );
}

function fmtx(x: number) {
  return x >= 1000 ? x.toExponential(2) + "x" : x.toFixed(x >= 10 ? 0 : 2) + "x";
}
