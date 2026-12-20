"use client";

import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { clock, get, Outlook, post, signed } from "@/lib/api";
import { useAccount } from "./account";
import { useMarket } from "./market-context";
import { EChart } from "./echart";
import { ErrorNote, Info, Skeleton } from "./ui";

/** Simulated P&L from now to the close: follow the advice policy vs hold. Refetched after each suggestion. */
export function OutlookChart({ sessionId, stamp, closed }: { sessionId: string; stamp: number | undefined; closed: boolean }) {
  const [o, setO] = useState<Outlook | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (stamp === undefined || closed) return;
    let stale = false;
    get<Outlook>(`/advisor/${sessionId}/outlook`)
      .then((x) => { if (!stale) { setO(x); setErr(null); } })
      .catch((e) => { if (!stale) setErr(e.message); });
    return () => { stale = true; };
  }, [sessionId, stamp, closed]);

  const opt = useMemo<EChartsOption | null>(() => {
    if (!o) return null;
    const mids = o.hold.counts.map((_, i) => (o.edges[i] + o.edges[i + 1]) / 2);
    const side = (name: string, c: number[], color: string, area: string) => ({
      name, type: "line" as const, step: "middle" as const, symbol: "none", lineStyle: { color, width: 1.5 }, itemStyle: { color },
      areaStyle: { color: area }, data: mids.map((m, i) => [m, (100 * c[i]) / o.n_paths]),
    });
    return {
      grid: { left: 44, right: 16, top: 30, bottom: 28 },
      tooltip: { trigger: "axis", valueFormatter: (v) => `${Number(v).toFixed(1)}%` },
      xAxis: { type: "value", min: o.edges[0], max: o.edges[o.edges.length - 1], splitNumber: 4, axisLabel: { formatter: (v: number) => signed(v, 0) } },
      yAxis: { type: "value", axisLabel: { formatter: (v: number) => `${v}%` } },
      series: [
        side("Hold", o.hold.counts, "#8b98a5", "rgba(139,152,165,0.15)"),
        side("Follow the advice", o.follow.counts, "#38bdf8", "rgba(56,189,248,0.18)"),
      ],
    };
  }, [o]);

  if (closed) return null;
  return (
    <div className="mt-5">
      <h3 className="mb-2 flex items-center gap-2 text-sm text-muted">
        Possible P&L from now to the close (USD)
        <Info text="Both choices run on the same simulated prices. 'Follow the advice' applies the app's own rule, the $1 minimum included, for the rest of the day. Model output with zero drift, not a promise." />
      </h3>
      {err?.startsWith("The last suggestion") ? <p className="text-xs text-muted">{err}</p> : err ? <ErrorNote text={err} /> : o && opt ? (
        <>
          <EChart option={opt} height={210} label="Simulated profit and loss to the close when following the advice and when holding; summary in the table below" />
          <table className="num mt-2 w-full text-xs">
            <thead className="text-left text-muted"><tr><th className="font-normal">From {clock(o.from_minute)}</th><th className="font-normal">Average</th><th className="font-normal">Middle 90%</th><th className="font-normal">Average of worst 5%</th></tr></thead>
            <tbody>
              {([["Follow the advice", o.follow], ["Hold", o.hold]] as const).map(([n, s]) => (
                <tr key={n} className="border-t border-border/50">
                  <td className="py-1 pr-2 font-sans">{n}</td><td>{signed(s.mean, 0)}</td><td>{signed(s.p5, 0)} to {signed(s.p95, 0)}</td><td>{signed(s.es95, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      ) : <Skeleton className="h-[210px]" />}
    </div>
  );
}

/** Pick any of the last 30 stored sessions to replay. */
export function ReplayDay({ onChanged }: { onChanged: () => void }) {
  const { status, apiDown, refreshStatus } = useMarket();
  const { user } = useAccount();
  const [days, setDays] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (apiDown) return;
    get<{ recent: string[] }>("/replay/sessions/SPY").then((x) => setDays([...x.recent].reverse())).catch(() => undefined);
  }, [apiDown]);

  if (status?.mode !== "replay" || !user?.admin) return null;
  const pick = async (session: string) => {
    setBusy(true);
    try {
      await post("/replay", { session });
      setErr(null);
      refreshStatus();
      onChanged();
    } catch (e) {
      setErr(String((e as Error).message ?? e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="space-y-2 text-sm">
      <label className="flex flex-wrap items-center gap-2 text-muted">
        Day to replay
        <select disabled={busy} value={status.session} onChange={(e) => pick(e.target.value)} className="num rounded-md border border-border bg-surface-2 px-2 py-1 text-text">
          {!days.includes(status.session) && <option>{status.session}</option>}
          {days.map((d) => <option key={d}>{d}</option>)}
        </select>
        <span className="text-xs">Changing the day restarts the clock and clears open advisor sessions.</span>
      </label>
      {err && <ErrorNote text={err} />}
    </div>
  );
}
