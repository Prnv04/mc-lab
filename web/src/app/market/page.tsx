"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { get, MarketRow, MarketView, pct, signed, usd, VixView } from "@/lib/api";
import { useMarket } from "@/components/market-context";
import { EChart } from "@/components/echart";
import { Card, ErrorNote, Skeleton, Tabs } from "@/components/ui";

/** Red to slate to green over -3% to +3%; the label always carries the sign too. */
function heat(change: number): string {
  const x = Math.max(-1, Math.min(1, change / 0.03));
  const mid = [42, 54, 68];
  const end = x >= 0 ? [21, 128, 61] : [185, 28, 28];
  return `rgb(${mid.map((m, i) => Math.round(m + (end[i] - m) * Math.abs(x))).join(",")})`;
}

const COLS: { key: keyof MarketRow; label: string }[] = [
  { key: "symbol", label: "Stock" },
  { key: "close", label: "Close" },
  { key: "change_pct", label: "Day change" },
  { key: "p_up", label: "P(up)" },
  { key: "lo90", label: "90% range, next close" },
  { key: "vol_annual", label: "Volatility (yearly)" },
];

const LIVE_LABEL: Partial<Record<keyof MarketRow, string>> = { close: "Price", p_up: "P(up on the day)", lo90: "90% range, today's close" };

export default function MarketPage() {
  const { status, apiDown, setGlow } = useMarket();
  const session = status?.session;
  const live = status?.mode === "live" && !!status.nyse?.open;
  const [index, setIndex] = useState<"sp100" | "sp500">("sp100");
  const name = index === "sp100" ? "S&P 100" : "S&P 500";
  const [mk, setMk] = useState<MarketView | null>(null);
  const [vix, setVix] = useState<VixView | null>(null);
  const [universe, setUniverse] = useState<string[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [find, setFind] = useState("");
  const [sort, setSort] = useState<{ key: keyof MarketRow; desc: boolean }>({ key: "dollar_volume", desc: true });

  useEffect(() => {
    if (apiDown) return;
    setGlow(null);
    let stop = false;
    const load = () => get<MarketView>(`/market?index=${index}`).then((m) => { if (!stop) { setMk(m); setErr(null); } }).catch((e) => { if (!stop) setErr(e.message); });
    load();
    // live: the first answer starts the price snapshots, so look again soon, then every minute
    const soon = live ? setTimeout(load, 8000) : undefined;
    const every = live ? setInterval(load, 60000) : undefined;
    get<VixView>("/vix").then(setVix).catch((e) => setErr(e.message));
    get<{ with_intraday_data: string[] }>("/universe").then((u) => setUniverse(u.with_intraday_data)).catch(() => undefined);
    return () => { stop = true; clearTimeout(soon); clearInterval(every); };
  }, [apiDown, session, setGlow, index, live]);

  const map = useMemo<EChartsOption | null>(() => {
    if (!mk) return null;
    const by = new Map<string, MarketRow[]>();
    const minShare = window.innerWidth < 768 ? 0.02 : 0.006; // smaller boxes cannot fit a label: see the tooltip or table
    const total = mk.rows.reduce((a, r) => a + r.dollar_volume, 0);
    mk.rows.forEach((r) => by.set(r.sector, [...(by.get(r.sector) ?? []), r]));
    return {
      tooltip: { trigger: "item" },
      series: [{
        type: "treemap", roam: false, nodeClick: false, breadcrumb: { show: false }, width: "100%", height: "100%", top: 0, left: 0,
        itemStyle: { borderColor: "#0a0e13", borderWidth: 1, gapWidth: 1 },
        upperLabel: { show: true, height: 18, color: "#8b98a5", fontSize: 10, backgroundColor: "#111821" },
        label: { color: "#fff", fontSize: 11, formatter: "{b}", overflow: "truncate" },
        data: Array.from(by, ([sector, rows]) => ({
          name: sector,
          itemStyle: { color: "#2a3644" },
          value: rows.reduce((a, r) => a + r.dollar_volume, 0),
          children: rows.map((r) => ({
            name: `${r.symbol}\n${signed(100 * r.change_pct, 1, "%")}`,
            value: r.dollar_volume,
            itemStyle: { color: heat(r.change_pct) },
            label: { show: r.dollar_volume / total > minShare },
          })),
        })),
      }],
    };
  }, [mk]);

  const vixOpt = useMemo<EChartsOption | null>(() => vix && {
    legend: { show: false },
    grid: { left: 36, right: 10, top: 12, bottom: 24 },
    xAxis: { type: "category", data: vix.history.map((h) => h.date.slice(0, 7)), axisLabel: { interval: 83 } },
    yAxis: { type: "value", scale: true },
    series: [{
      name: "VIX", type: "line", symbol: "none", data: vix.history.map((h) => h.vix), lineStyle: { color: "#fbbf24", width: 1.5 },
      markLine: {
        symbol: "none", silent: true, lineStyle: { color: "#8b98a5", type: "dashed" }, label: { show: false },
        data: [{ yAxis: 15 }, { yAxis: 25 }],
      },
    }],
  }, [vix]);

  const rows = useMemo(() => {
    const f = find.trim().toLowerCase();
    return (mk?.rows ?? [])
      .filter((r) => !f || r.symbol.toLowerCase().includes(f) || r.name.toLowerCase().includes(f))
      .sort((a, b) => {
        const x = a[sort.key] as string | number, y = b[sort.key];
        const c = typeof x === "string" ? x.localeCompare(String(y)) : x - Number(y);
        return sort.desc ? -c : c;
      });
  }, [mk, find, sort]);

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Market</h1>
        <p className="mt-1 max-w-3xl text-sm text-muted">
          {mk?.live_at
            ? `The ${name} now, refreshed every minute from IEX prices. Ranges are for today's close.`
            : `The ${name} at its last completed session${mk ? ` (${mk.asof})` : ""}.${status?.mode === "replay" ? " The session being replayed is left out, so nothing here looks ahead." : ""}`}
        </p>
      </div>
      <Tabs label="Index" value={index} onChange={(v) => { setMk(null); setIndex(v); }} options={[{ value: "sp100", label: "S&P 100" }, { value: "sp500", label: "S&P 500" }]} />
      {err && <ErrorNote text={err} />}
      <div className="grid gap-5 lg:grid-cols-[2fr_1fr]">
        <Card title={`${name} heatmap`} info="Each box is a stock, grouped by sector. Size: 20-day average dollar volume (not market cap, which the stored data does not have). Colour: change on the day, full red or green at 3%.">
          {map && mk ? (
            <EChart option={map} height={460} label={`Heatmap of ${mk.rows.length} ${name} stocks by day change${mk.live_at ? " today" : ` on ${mk.asof}`}; the table below has the same numbers`} />
          ) : <Skeleton className="h-[460px]" />}
        </Card>
        <Card title="How nervous is the market?" info="VIX: the S&P 500 volatility implied by 30-day options, in percent per year. VIX9D and VIX3M are the 9-day and 3-month versions. The cut-offs 15 and 25 (dashed) are rules of thumb.">
          {vix ? (
            <div className="space-y-4">
              <div className="flex items-baseline gap-3">
                <span className="num text-4xl font-semibold">{vix.vix.toFixed(1)}</span>
                <span className={`rounded-md px-2 py-1 text-sm font-medium ${vix.regime === "stressed" ? "bg-down/20 text-down-soft" : vix.regime === "calm" ? "bg-up/20 text-up-soft" : "bg-gold/15 text-gold"}`}>{vix.regime}</span>
              </div>
              <p className="text-sm text-muted">
                Higher than on {pct(vix.percentile_1y, 0)} of days in the last year. It implies moves of about
                +/- {pct(vix.implied_daily_move, 2)} a day in the S&P 500 (one standard deviation).
              </p>
              <dl className="num grid grid-cols-3 gap-2 text-center">
                {([["9 days", vix.vix9d], ["30 days", vix.vix], ["3 months", vix.vix3m]] as const).map(([l, v]) => (
                  <div key={l} className="rounded-lg bg-surface-2 p-2"><dt className="text-xs text-muted">{l}</dt><dd>{v?.toFixed(1) ?? "-"}</dd></div>
                ))}
              </dl>
              <p className="text-sm">{vix.inverted ? "Inverted: the next month is priced as riskier than the next three." : "Upward sloping: the usual shape."}</p>
              {vixOpt && <EChart option={vixOpt} height={150} label="VIX closing level over the last year, with the 15 and 25 cut-offs dashed" />}
              <p className="text-xs text-muted">At the close of {vix.asof}</p>
            </div>
          ) : <Skeleton className="h-[460px]" />}
        </Card>
      </div>
      <Card title="Every stock" info={mk ? `Model: ${mk.model}. ${mk.live_at ? "P(up on the day) is the chance of closing above yesterday's close from the current price, with no view on direction." : "P(up) sits just under 50% for every stock because the model claims no view on direction."}` : undefined}>
        <input type="search" value={find} onChange={(e) => setFind(e.target.value)} placeholder="Find a stock" aria-label="Find a stock"
          className="mb-3 w-full rounded-md border border-border bg-surface-2 px-3 py-1.5 text-sm sm:w-64" />
        <div className="max-h-[520px] overflow-auto">
          <table className="num w-full min-w-[720px] text-sm">
            <thead className="sticky top-0 bg-surface text-xs text-muted">
              <tr>
                {COLS.map((c) => (
                  <th key={c.key} className="py-2 pr-4 text-left font-normal" aria-sort={sort.key === c.key ? (sort.desc ? "descending" : "ascending") : "none"}>
                    <button className="hover:text-text" onClick={() => setSort((s) => ({ key: c.key, desc: s.key === c.key ? !s.desc : c.key !== "symbol" }))}>
                      {mk?.live_at ? LIVE_LABEL[c.key] ?? c.label : c.label}{sort.key === c.key ? (sort.desc ? " ↓" : " ↑") : ""}
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.symbol} className="border-t border-border/50">
                  <td className="py-1.5 pr-4 font-sans">
                    <Link className="font-medium text-accent hover:underline" href={`/stock/${r.symbol}`}>{r.symbol}</Link>{" "}
                    <span className="text-xs text-muted">{r.name}</span>
                  </td>
                  <td className="pr-4">{usd(r.close)}</td>
                  <td className={`pr-4 ${r.change_pct >= 0 ? "text-up-soft" : "text-down-soft"}`}>{r.change_pct >= 0 ? "▲" : "▼"} {signed(100 * r.change_pct, 2, "%")}</td>
                  <td className="pr-4">{pct(r.p_up)}</td>
                  <td className="pr-4">{usd(r.lo90)} - {usd(r.hi90)}</td>
                  <td>{pct(r.vol_annual)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {mk && !rows.length && <p className="py-6 text-center text-sm text-muted">No {name} stock matches &quot;{find}&quot;.</p>}
        </div>
        <p className="mt-3 text-xs text-muted">Open any stock for its full forecast; a stock not used before ({universe.length} are ready) takes about a minute to load. Ranges are model output, not certain.</p>
      </Card>
    </div>
  );
}
