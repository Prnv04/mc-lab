"use client";

import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { Accuracy, get, pct, signed, usd } from "@/lib/api";
import { useMarket } from "@/components/market-context";
import { EChart } from "@/components/echart";
import { Card, ErrorNote, Skeleton, Stat, Tabs } from "@/components/ui";

const MODEL: Record<string, string> = {
  ensemble: "Ensemble", fhs: "Filtered hist. sim.", garch_t: "GARCH-t", gjr_t: "GJR-GARCH-t",
  gbm_histvol: "GBM (63-day vol)", har_rv_iv: "HAR-RV-IV", heston_hist: "Heston",
};
const POLICY: Record<string, string> = {
  advisor_live: "Advisor (as in this app)", advisor_dp_har: "Full plan, no $1 minimum", dp_gbm_histvol: "Same solver, simpler volatility", almgren_chriss: "Almgren-Chriss (sells out)",
  myopic_mc: "One step ahead only", twap: "TWAP (sells out evenly)", hold: "Hold",
};
const HORIZON = [
  { value: "1d", label: "1 day" },
  { value: "rod_1000", label: "From 10:00" },
  { value: "rod_1200", label: "From 12:00" },
  { value: "rod_1400", label: "From 14:00" },
];

export default function AccuracyPage() {
  const { apiDown } = useMarket();
  const [d, setD] = useState<Accuracy | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [h, setH] = useState("1d");

  useEffect(() => {
    if (apiDown) return;
    get<Accuracy>("/accuracy").then((x) => { setD(x); setErr(null); }).catch((e) => setErr(e.message));
  }, [apiDown]);

  const models = useMemo(
    () => (d?.forecast_models ?? []).filter((m) => m.horizon === h).sort((a, b) => a.crps_mean - b.crps_mean),
    [d, h],
  );
  const cov = useMemo<EChartsOption>(() => ({
    legend: { show: false },
    grid: { left: 130, right: 24, top: 28, bottom: 30 },
    tooltip: { trigger: "axis", valueFormatter: (v) => pct(Number(v)) },
    xAxis: { type: "value", min: 0.7, max: 0.9, axisLabel: { formatter: (v: number) => pct(v, 0) } },
    yAxis: { type: "category", inverse: true, data: models.map((m) => MODEL[m.model] ?? m.model) },
    series: [{
      type: "scatter", name: "Inside the 80% range", symbolSize: 11, data: models.map((m) => m.cov80_mean), itemStyle: { color: "#38bdf8" },
      markLine: { symbol: "none", silent: true, data: [{ xAxis: 0.8 }], lineStyle: { color: "#e6edf3", type: "dashed" }, label: { formatter: "ideal 80%", color: "#8b98a5", position: "start" } },
      markArea: { silent: true, itemStyle: { color: "rgba(74,222,128,0.07)" }, data: [[{ xAxis: 0.75 }, { xAxis: 0.85 }]] },
    }],
  }), [models]);

  const cfg = d?.forecast_config;
  const bt = d?.advisor_backtest;
  const btc = d?.advisor_backtest_config;
  const adv = bt?.advisor_live ?? bt?.advisor_dp_har;
  const pt = d?.paper_trading;

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Accuracy</h1>
        <p className="mt-1 max-w-3xl text-sm text-muted">
          How the forecasts and the advisor did on days they had never seen. These are measured results, misses included.
        </p>
      </div>
      {err && <ErrorNote text={err} />}
      {!d && !err && <Skeleton className="h-96" />}
      {models.length > 0 && cfg && (
        <Card title="Do the price ranges hold up?" info="An honest 80% range should contain the outcome 80% of the time. The shaded band, 75% to 85%, is the target range used in the tests.">
          <div className="mb-4 overflow-x-auto"><Tabs label="Forecast of the close, made at" value={h} options={HORIZON} onChange={setH} /></div>
          <div className="grid gap-6 lg:grid-cols-2">
            <EChart option={cov} height={280} label="Share of outcomes inside the 80% range, per model; same numbers in the table" />
            <div className="overflow-x-auto">
              <table className="num w-full min-w-[480px] text-sm">
                <thead className="text-left text-xs text-muted">
                  <tr><th className="py-1 font-normal">Model</th><th className="font-normal">CRPS x10,000</th><th className="font-normal">80% range</th><th className="font-normal">95% range</th><th className="font-normal">PIT gap</th><th className="font-normal">vs GBM</th></tr>
                </thead>
                <tbody>
                  {models.map((m) => (
                    <tr key={m.model} className="border-t border-border/50">
                      <td className="py-1.5 pr-3 font-sans">{MODEL[m.model] ?? m.model}</td>
                      <td>{(1e4 * m.crps_mean).toFixed(1)}</td>
                      <td>{pct(m.cov80_mean)}</td>
                      <td>{pct(m.cov95_mean)}</td>
                      <td>{m.pit_ks.toFixed(3)}</td>
                      <td>{m.model === "gbm_histvol" || m.dm_stat_vs_gbm == null ? "-" : signed(m.dm_stat_vs_gbm, 1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="mt-3 text-xs leading-relaxed text-muted">
                CRPS: average forecast error, lower is better. PIT gap: distance from perfect calibration, 0 is ideal. vs
                GBM: Diebold-Mariano statistic; below -2 is clearly better than the simple model.
              </p>
            </div>
          </div>
          <p className="mt-3 text-xs text-muted">{cfg.tickers.join(", ")}; {cfg.heldout_from} to {cfg.last_day}; mean of {cfg.seeds.length} seeds.</p>
        </Card>
      )}
      {bt && adv && btc && (
        <Card title="Does the advice reduce risk?" info="Each policy trades the same real 1-minute prices. The swing ratio compares the standard deviation of daily P&L with just holding; 1 means no reduction.">
          <div className="mb-4 grid gap-3 sm:grid-cols-3">
            <Stat label="Daily P&L swing vs holding" value={`${adv.std_ratio_vs_hold?.toFixed(2)}x`} sub={`95% CI ${adv.std_ratio_ci_lo?.toFixed(2)} to ${adv.std_ratio_ci_hi?.toFixed(2)}`} />
            <Stat label="Average loss, worst 5% of days" value={usd(-adv.cvar95, 0)} sub={bt.hold ? `holding: ${usd(-bt.hold.cvar95, 0)}` : undefined} />
            <Stat label="Trading cost per day" value={usd(adv.mean_cost)} />
          </div>
          <div className="overflow-x-auto">
            <table className="num w-full min-w-[560px] text-sm">
              <thead className="text-left text-xs text-muted">
                <tr><th className="py-1 font-normal">Policy</th><th className="font-normal">Mean P&L</th><th className="font-normal">Std</th><th className="font-normal">Swing vs hold</th><th className="font-normal">Cost</th></tr>
              </thead>
              <tbody>
                {Object.entries(bt).filter(([k]) => k in POLICY).sort((a, b) => a[1].std_pnl - b[1].std_pnl).map(([k, r]) => (
                  <tr key={k} className={`border-t border-border/50 ${k === "advisor_live" ? "text-accent" : ""}`}>
                    <td className="py-1.5 pr-3 font-sans">{POLICY[k] ?? k}</td>
                    <td>{signed(r.mean_pnl, 1)}</td>
                    <td>{r.std_pnl.toFixed(0)}</td>
                    <td>{k === "hold" || r.std_ratio_vs_hold == null ? "1.00x" : `${r.std_ratio_vs_hold.toFixed(2)}x`}</td>
                    <td>{usd(r.mean_cost)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-xs leading-relaxed text-muted">
            USD per stock per day on a position of about {usd(btc.position_usd, 0)}, {btc.n_days} days for each of{" "}
            {btc.tickers.length} stocks. The advisor has no view on direction, so differences in mean P&L reflect how
            prices moved in this window, not skill.
          </p>
        </Card>
      )}
      {d && (
        <div className="grid gap-5 md:grid-cols-2">
          <Card title="Suggestions logged in this app" info="Every suggestion is stored and compared with the close once its day ends. Replayed days count too, so this checks that the log works; it is not a track record.">
            {pt && pt.n > 0 ? (
              <dl className="num grid grid-cols-2 gap-y-2 text-sm">
                <dt className="text-muted">Suggestions scored</dt><dd className="text-right">{pt.n}</dd>
                <dt className="text-muted">Of which trades</dt><dd className="text-right">{pt.trades}</dd>
                <dt className="text-muted">Gain vs holding, total</dt><dd className="text-right">{pt.total_gain == null ? "-" : signed(pt.total_gain, 2, " USD")}</dd>
              </dl>
            ) : <p className="text-sm text-muted">Nothing scored yet. Run an advisor session to the close to see it here.</p>}
            {pt && pt.trades > 0 && pt.trades < 100 && <p className="mt-3 text-xs text-gold">Only {pt.trades} trades, some or all on replayed days: far too few to judge anything.</p>}
          </Card>
          <Card title="Data freshness">
            <dl className="num grid grid-cols-2 gap-y-2 text-sm">
              {Object.entries(d.data_freshness).map(([t, v]) => (
                <div key={t} className="contents"><dt className="text-muted">{t}</dt><dd className="text-right">{v}</dd></div>
              ))}
            </dl>
            <p className="mt-3 text-xs text-muted">Last stored full session of 1-minute bars.</p>
          </Card>
        </div>
      )}
    </div>
  );
}
