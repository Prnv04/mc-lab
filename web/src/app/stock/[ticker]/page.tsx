"use client";

import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { Bar, clock, Forecast, get, pct, Quote, usd, VixView } from "@/lib/api";
import { stepVariances } from "@/lib/fan";
import { useMarket } from "@/components/market-context";
import { EChart } from "@/components/echart";
import { PathRain } from "@/components/path-rain";
import { PriceChart } from "@/components/price-chart";
import { OptionsCard, YesterdayCard } from "@/components/stock-extras";
import { Card, Change, ErrorNote, Flash, Skeleton, Stat, Tabs } from "@/components/ui";

type Horizon = "eod" | "1d" | "1w" | "1m";
const HORIZONS: { value: Horizon; label: string }[] = [
  { value: "eod", label: "Today" },
  { value: "1d", label: "1D" },
  { value: "1w", label: "1W" },
  { value: "1m", label: "1M" },
];
const MODELS = [
  { value: "ensemble", label: "Ensemble" },
  { value: "har_rv_iv", label: "HAR-RV-IV" },
  { value: "gjr_t", label: "GJR-GARCH-t" },
  { value: "gbm_histvol", label: "GBM (63-day vol)" },
];
const HORIZON_TEXT: Record<Horizon, string> = { eod: "today's close", "1d": "tomorrow's close", "1w": "a week out", "1m": "a month out" };

export default function StockPage() {
  const { ticker: raw } = useParams<{ ticker: string }>();
  const ticker = (raw ?? "SPY").toUpperCase();
  const router = useRouter();
  const { status, apiDown, setGlow, subscribe, onMessage } = useMarket();
  const day = status?.session;
  const [vix, setVix] = useState<VixView | null>(null);

  useEffect(() => {
    if (apiDown) return;
    get<VixView>("/vix").then(setVix).catch(() => undefined);
  }, [apiDown, day]);
  const [universe, setUniverse] = useState<string[]>([]);
  const [quote, setQuote] = useState<Quote | null>(null);
  const [bars, setBars] = useState<Bar[]>([]);
  const [session, setSession] = useState<string>("");
  const [eod, setEod] = useState<Forecast | null>(null);
  const [fc, setFc] = useState<Forecast | null>(null);
  const [horizon, setHorizon] = useState<Horizon>("eod");
  const [model, setModel] = useState("ensemble");
  const [err, setErr] = useState<string | null>(null);
  const [run, setRun] = useState(0);

  const refresh = useCallback(() => {
    get<Quote>(`/quote/${ticker}`).then((q) => {
      setQuote(q);
      setGlow(q.change_pct);
    }).catch((e) => setErr(String(e.message ?? e)));
    get<{ bars: Bar[]; session: string }>(`/bars/${ticker}`).then((b) => {
      setBars(b.bars);
      setSession(b.session);
    }).catch(() => undefined);
  }, [ticker, setGlow]);

  // Refetch when the API comes back (the page may load while the API is still starting).
  useEffect(() => {
    if (apiDown) return;
    get<{ with_intraday_data: string[] }>("/universe").then((u) => setUniverse(u.with_intraday_data)).catch(() => undefined);
  }, [apiDown]);

  useEffect(() => {
    refresh();
    subscribe([ticker], []);
    return onMessage((m) => {
      if (m.ticker !== ticker) return;
      if (m.type === "tick") refresh();
      if (m.type === "forecast") setEod(m.forecast as Forecast);
    });
  }, [ticker, refresh, subscribe, onMessage, day, apiDown]);

  useEffect(() => {
    get<Forecast>(`/forecast/${ticker}?horizon=eod&model=ensemble`).then(setEod).catch(() => undefined);
  }, [ticker, day, apiDown]);

  useEffect(() => {
    setFc(null);
    get<Forecast>(`/forecast/${ticker}?horizon=${horizon}&model=${model}`)
      .then((f) => {
        setFc(f);
        setErr(null);
      })
      .catch((e) => setErr(String(e.message ?? e)));
  }, [ticker, horizon, model, eod?.minute, day, apiDown]);

  const hist = useMemo<EChartsOption | null>(() => {
    if (!fc) return null;
    const { edges, counts } = fc.histogram;
    const mids = counts.map((_, i) => (edges[i] + edges[i + 1]) / 2);
    const total = counts.reduce((a, b) => a + b, 0);
    return {
      tooltip: { trigger: "axis", valueFormatter: (v) => pct(Number(v), 2) },
      xAxis: { type: "value", min: edges[0], max: edges[edges.length - 1], axisLabel: { formatter: (v: number) => v.toFixed(0) } },
      yAxis: { type: "value", axisLabel: { formatter: (v: number) => pct(v, 0) } },
      series: [
        {
          type: "bar",
          barWidth: "95%",
          data: mids.map((m, i) => ({
            value: [m, counts[i] / total],
            itemStyle: { color: m >= fc.price ? "rgba(74,222,128,0.6)" : "rgba(248,113,113,0.6)" },
          })),
          markLine: {
            symbol: "none",
            label: { formatter: `now ${fc.price.toFixed(2)}`, color: "#e6edf3" },
            lineStyle: { color: "#e6edf3", type: "dashed" },
            data: [{ xAxis: fc.price }],
          },
        },
      ],
    };
  }, [fc]);

  const fanOpt = useMemo<EChartsOption | null>(() => {
    if (!fc || fc.horizon === "eod") return null;
    const x = fc.fan.map((f) => f.t);
    const band = (lo: keyof Forecast["fan"][number], hi: keyof Forecast["fan"][number], name: string, a: number) => [
      { name, type: "line" as const, stack: name, data: fc.fan.map((f) => f[lo] as number), lineStyle: { opacity: 0 }, symbol: "none" },
      { name, type: "line" as const, stack: name, data: fc.fan.map((f) => (f[hi] as number) - (f[lo] as number)), lineStyle: { opacity: 0 }, symbol: "none", areaStyle: { color: `rgba(56,189,248,${a})` } },
    ];
    return {
      legend: { show: false },
      tooltip: { trigger: "axis", show: false },
      xAxis: { type: "category", data: x, boundaryGap: false },
      yAxis: { type: "value", scale: true },
      series: [
        ...band("p5", "p95", "5-95%", 0.18),
        ...band("p25", "p75", "25-75%", 0.3),
        { name: "median", type: "line", data: fc.fan.map((f) => f.p50), symbol: "none", lineStyle: { color: "#e6edf3", width: 1.5 } },
      ],
    };
  }, [fc]);

  const lo = fc?.price_quantiles["q0.05"];
  const hi = fc?.price_quantiles["q0.95"];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <div>
          <label className="sr-only" htmlFor="tk">Ticker</label>
          <select
            id="tk"
            value={ticker}
            onChange={(e) => router.push(`/stock/${e.target.value}`)}
            className="rounded-md border border-border bg-surface px-2 py-1 text-lg font-semibold"
          >
            {(universe.length ? universe : [ticker]).map((t) => <option key={t}>{t}</option>)}
          </select>
        </div>
        {quote ? (
          <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <Flash value={quote.price} className="text-3xl font-semibold">{usd(quote.price)}</Flash>
            <Change value={quote.change} pctValue={quote.change_pct} />
            <span className="text-xs text-muted">vs previous close {usd(quote.prev_close)} - {quote.source}</span>
          </div>
        ) : (
          <Skeleton className="h-9 w-72" />
        )}
        <div className="ml-auto flex flex-wrap gap-2">
          <Tabs label="Forecast horizon" value={horizon} options={HORIZONS} onChange={setHorizon} />
          <label className="sr-only" htmlFor="model">Model</label>
          <select id="model" value={model} onChange={(e) => setModel(e.target.value)} className="rounded-lg border border-border bg-surface px-2 text-sm">
            {MODELS.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
          </select>
        </div>
      </div>

      {err && <ErrorNote text={err} />}

      <Card
        title={`Where ${ticker} may close today`}
        info="Line: today's 1-minute prices. Dashed lines: 5, 25, 50, 75 and 95% quantiles of the simulated price from now to the close (ensemble, zero drift). Rest-of-day variance = the day's open-to-close forecast times the usual share of variance still to come, adjusted by how volatile the day has been so far."
      >
        {session ? <PriceChart bars={bars} fan={eod?.fan ?? null} session={session} /> : <Skeleton className="h-[380px]" />}
      </Card>

      {fc ? (
        <>
          <div className="flex flex-wrap items-center gap-3 rounded-lg border border-border bg-surface px-4 py-2 text-sm">
            <span className="text-muted">Error on the 5% and 95% bounds:</span>
            <span className="num">Simulation error +/- {usd(fc.error_badge.simulation_error_usd, 3)}</span>
            <span className="text-border">|</span>
            <span className="num">Model uncertainty +/- {usd(fc.error_badge.model_uncertainty_usd)}</span>
            <span className="text-xs text-muted">({fc.n_draws.toLocaleString()} draws; as of {clock(fc.minute)}, {fc.session})</span>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label={`P(up by ${HORIZON_TEXT[horizon]})`} value={pct(fc.p_up)} sub={`+/- ${pct(fc.numerical_se.p_up ?? 0, 2)} simulation, +/- ${pct(fc.model_spread.p_up ?? 0, 1)} between models`}
              info="Share of simulated prices above the current price. Zero drift, so this is near 50%: heavy tails and the median shift move it slightly." />
            <Stat label="Expected range (90%)" value={lo && hi ? `${usd(lo)} - ${usd(hi)}` : "-"} sub={lo && hi ? `${pct(lo / fc.price - 1)} to +${pct(hi / fc.price - 1)}` : undefined}
              info="5% and 95% quantiles of the simulated price at the horizon." />
            <Stat label="VaR / ES 95% (per share)" value={`${usd(fc.var95_usd_per_share)} / ${usd(fc.es95_usd_per_share)}`} sub="loss not exceeded 95% of the time / average loss beyond it"
              info="Value at risk and expected shortfall of one share over the horizon, from the simulated distribution." />
            <Stat label="Forecast volatility" value={pct(fc.stats.sigma, 2)} sub={`to ${HORIZON_TEXT[horizon]}${vix ? `; VIX implies ${pct(vix.implied_daily_move, 2)} a day for the S&P 500` : ""}`}
              info="Standard deviation of the simulated log return to the horizon." />
          </div>
        </>
      ) : (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-24" />)}</div>
      )}

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title={`Simulated paths to ${HORIZON_TEXT[horizon]}`} info="1,000 illustrative paths drawn with the forecast's variance over time; they collapse into the 5-95% fan. The statistics above come from the API's 8,192+ draws.">
          <div className="mb-2 flex justify-end">
            <button onClick={() => setRun((r) => r + 1)} className="rounded-md bg-accent/15 px-3 py-1 text-sm text-accent hover:bg-accent/25">
              Run 1,000 paths
            </button>
          </div>
          {fc ? (
            <PathRain key={`${fc.horizon}-${fc.model}`} S0={fc.price} stepVar={stepVariances(fc.fan)} n={1000} height={300} runKey={run}
              label={`Animation of 1,000 simulated ${ticker} paths to ${HORIZON_TEXT[horizon]}`} />
          ) : (
            <Skeleton className="h-[300px]" />
          )}
        </Card>
        <Card title={`Distribution of the price at ${HORIZON_TEXT[horizon]}`} info="Histogram of the simulated prices; green above the current price, red below.">
          {hist ? <EChart option={hist} height={330} label={`Histogram of simulated ${ticker} prices at ${HORIZON_TEXT[horizon]}, with the current price marked`} /> : <Skeleton className="h-[330px]" />}
        </Card>
      </div>

      {fanOpt && (
        <Card title={`Fan chart to ${HORIZON_TEXT[horizon]}`} info="Quantile bands by trading day: today's remaining variance plus the next-day forecast for each further day (flat term structure).">
          <EChart option={fanOpt} height={280} label={`Fan chart of ${ticker} price quantiles by trading day`} />
        </Card>
      )}

      <YesterdayCard ticker={ticker} />
      <OptionsCard ticker={ticker} />

      {fc && fc.notes.length > 0 && (
        <ul className="space-y-1 text-xs text-muted">
          {fc.notes.map((n) => <li key={n}>Note: {n}</li>)}
          <li>Model weights: {Object.entries(fc.weights).map(([k, v]) => `${k} ${pct(v, 0)}`).join(", ")}</li>
        </ul>
      )}
    </div>
  );
}
