"use client";

import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { clock, get, OptionsView, pct, signed, usd, Yesterday } from "@/lib/api";
import { useMarket } from "./market-context";
import { EChart } from "./echart";
import { Card, ErrorNote, Skeleton, Tabs } from "./ui";

/** The previous session's forecast, rebuilt from data before its open, against the real path. */
export function YesterdayCard({ ticker }: { ticker: string }) {
  const { status, apiDown } = useMarket();
  // the finished day changes at the close, not only when the date does
  const session = status && `${status.session}${status.minute >= status.session_minutes}`;
  const [y, setY] = useState<Yesterday | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (apiDown || !session) return;
    let stale = false;
    setY(null);
    get<Yesterday>(`/forecast/${ticker}/yesterday`)
      .then((x) => { if (!stale) { setY(x); setErr(null); } })
      .catch((e) => { if (!stale) setErr(e.message); });
    return () => { stale = true; };
  }, [ticker, session, apiDown]);

  const opt = useMemo<EChartsOption | null>(() => {
    if (!y) return null;
    const pts = y.fan.map((f) => ({ ...f, m: Number(f.t.replace("minute ", "")) }));
    const line = (name: string, data: number[][], color: string, width: number, dashed = false) =>
      ({ name, type: "line" as const, symbol: "none", data, lineStyle: { color, width, type: dashed ? ("dashed" as const) : ("solid" as const) }, itemStyle: { color } });
    return {
      legend: { show: false },
      grid: { left: 56, right: 16, top: 12, bottom: 28 },
      tooltip: { trigger: "axis", valueFormatter: (v) => usd(Number(v)) },
      xAxis: { type: "value", min: 0, max: 390, interval: 120, axisLabel: { formatter: (v: number) => clock(v), showMaxLabel: false } },
      yAxis: { type: "value", scale: true },
      series: [
        line("95%", pts.map((p) => [p.m, p.p95]), "rgba(157,178,255,0.6)", 1, true),
        line("75%", pts.map((p) => [p.m, p.p75]), "rgba(157,178,255,0.95)", 1, true),
        line("25%", pts.map((p) => [p.m, p.p25]), "rgba(157,178,255,0.95)", 1, true),
        line("5%", pts.map((p) => [p.m, p.p5]), "rgba(157,178,255,0.6)", 1, true),
        line("what happened", y.realized.map((r) => [r.minute, r.price]), "#e6edf3", 2),
      ],
    };
  }, [y]);

  return (
    <Card title="The last finished day: forecast vs what happened" info="The forecast as it would have been at the open of the last finished session, using only earlier data, with the real prices on top. About one close in ten should land outside the 90% range.">
      {err ? <ErrorNote text={err} /> : y && opt ? (
        <>
          <EChart option={opt} height={250} label={`${ticker} on ${y.session}: forecast bands from the open and the real price path`} />
          <p className="mt-2 text-sm">
            {y.session}: closed at <span className="num">{usd(y.close)}</span>,{" "}
            <span className={y.inside_90 ? "text-up-soft" : "text-gold"}>{y.inside_50 ? "inside the middle 50% of the forecast" : y.inside_90 ? "inside the 90% range" : "outside the 90% range"}</span>{" "}
            <span className="num text-muted">(90% range: {usd(y.quantiles.p5)} - {usd(y.quantiles.p95)})</span>.
          </p>
        </>
      ) : <Skeleton className="h-[280px]" />}
    </Card>
  );
}

export function OptionsCard({ ticker }: { ticker: string }) {
  const { apiDown } = useMarket();
  const [kind, setKind] = useState<"call" | "put">("call");
  const [expiry, setExpiry] = useState<string | null>(null);
  const [o, setO] = useState<OptionsView | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => setExpiry(null), [ticker]);
  useEffect(() => {
    if (apiDown) return;
    let stale = false;
    setO(null);
    get<OptionsView>(`/options/${ticker}?kind=${kind}${expiry ? `&expiry=${expiry}` : ""}`)
      .then((x) => { if (!stale) { setO(x); setErr(null); } })
      .catch((e) => { if (!stale) setErr(e.message); });
    return () => { stale = true; };
  }, [ticker, kind, expiry, apiDown]);

  return (
    <Card title="Options: model price vs market price" info="Monte Carlo and Black-Scholes use the same model, so their gap is simulation error. The gap to the market is model error: our volatility differs from the one option traders are pricing. Delta and vega come from automatic differentiation of the simulation.">
      <div className="mb-3 flex flex-wrap items-center gap-3 text-sm">
        <Tabs label="Option type" value={kind} options={[{ value: "call", label: "Calls" }, { value: "put", label: "Puts" }]} onChange={setKind} />
        {o && (
          <label className="flex items-center gap-2 text-muted">Expiry
            <select value={o.expiry} onChange={(e) => setExpiry(e.target.value)} className="field num !w-auto text-text">
              {o.expiries.map((e) => <option key={e}>{e}</option>)}
            </select>
          </label>
        )}
      </div>
      {err ? <ErrorNote text={err} /> : o ? (
        <>
          {o.rows.length ? (
            <div className="overflow-x-auto">
              <table className="num w-full min-w-[760px] whitespace-nowrap text-sm">
                <thead className="text-left text-xs text-muted">
                  <tr>{["Strike", "Monte Carlo", "Black-Scholes", "Market (bid - ask)", "Market minus model", "Delta", "Vega (per 1%)"].map((h) => <th key={h} className="py-1 pr-3 font-normal">{h}</th>)}</tr>
                </thead>
                <tbody>
                  {o.rows.map((r) => (
                    <tr key={r.strike} className="border-t border-border/50">
                      <td className="py-1.5 pr-3 font-medium">{r.strike}</td>
                      <td className="pr-3">{usd(r.mc)} <span className="text-xs text-muted">+/- {r.mc_se.toFixed(3)}</span></td>
                      <td className="pr-3">{usd(r.bs)}</td>
                      <td className="pr-3">{usd(r.bid)} - {usd(r.ask)}</td>
                      <td className="pr-3 text-gold">{signed(r.model_error, 2)}</td>
                      <td className="pr-3">{r.delta.toFixed(2)}</td>
                      <td>{r.vega_per_pt.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : <p className="text-sm text-muted">No live bid and ask were stored for this expiry. Pick another one.</p>}
          <p className="mt-3 text-xs leading-relaxed text-muted">
            Option prices saved on {o.snapshot}, stock price {usd(o.spot)} from {o.spot_date}; this does not follow the
            replay clock. Model volatility {pct(o.sigma)} a year, rate {pct(o.rate, 2)}. European exercise and no
            dividends are assumed; listed stock options can be exercised early.
          </p>
        </>
      ) : <Skeleton className="h-64" />}
    </Card>
  );
}
