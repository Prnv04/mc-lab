"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { EChartsOption } from "echarts";
import { Bar, clock, Forecast, get, pct, post, Quote, TickerState, usd, VixView } from "@/lib/api";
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
const HORIZON_TEXT: Record<Horizon, string> = { eod: "today's close", "1d": "the next session's close", "1w": "a week out", "1m": "a month out" };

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
  const [universe, setUniverse] = useState<{ ready: string[]; all: string[] }>({ ready: [], all: [] });
  const [tk, setTk] = useState<TickerState | null>(null);
  const ready = tk?.ticker === ticker && tk.state === "ready";
  const [quote, setQuote] = useState<Quote | null>(null);
  const [bars, setBars] = useState<Bar[]>([]);
  const [session, setSession] = useState<string>("");
  const [eod, setEod] = useState<Forecast | null>(null);
  const [fc, setFc] = useState<Forecast | null>(null);
  const [picked, setPicked] = useState<Horizon>("eod");
  // after the close there is nothing left of today to forecast
  const over = !!status && status.minute >= status.session_minutes;
  const horizon = over && picked === "eod" ? "1d" : picked;
  const [model, setModel] = useState("ensemble");
  const [err, setErr] = useState<string | null>(null);
  const [run, setRun] = useState(0);

  const shown = useRef(ticker); // a slow answer for the previous stock must not replace this one
  shown.current = ticker;
  const refresh = useCallback(() => {
    get<Quote>(`/quote/${ticker}`).then((q) => {
      if (shown.current !== ticker) return;
      setQuote(q);
      setGlow(q.change_pct);
    }).catch((e) => { if (shown.current === ticker) setErr(String(e.message ?? e)); });
    get<{ bars: Bar[]; session: string }>(`/bars/${ticker}`).then((b) => {
      if (shown.current !== ticker) return;
      setBars(b.bars);
      setSession(b.session);
    }).catch(() => undefined);
  }, [ticker, setGlow]);

  // Refetch when the API comes back (the page may load while the API is still starting).
  useEffect(() => {
    if (apiDown) return;
    get<{ with_intraday_data: string[]; sp500?: { symbols: string[] } }>("/universe")
      .then((u) => setUniverse({ ready: u.with_intraday_data, all: Array.from(new Set([...u.with_intraday_data, ...(u.sp500?.symbols ?? [])])).sort() }))
      .catch(() => undefined);
  }, [apiDown, ready]);

  // A stock outside the stored set is fetched the first time someone opens it.
  useEffect(() => {
    if (apiDown) return;
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;
    setTk(null);
    setQuote(null);
    setBars([]);
    setEod(null);
    setErr(null);
    const check = async (add: boolean) => {
      try {
        let s = await get<TickerState>(`/universe/${ticker}`);
        if (s.state === "available" && add && !s.detail) s = await post<TickerState>(`/universe/${ticker}/prepare`, {});
        if (stop) return;
        setTk(s);
        if (s.state === "preparing") timer = setTimeout(() => check(false), 3000);
      } catch (e) {
        if (!stop) setErr(String((e as Error).message ?? e));
      }
    };
    check(true);
    return () => { stop = true; clearTimeout(timer); };
  }, [ticker, apiDown]);

  useEffect(() => {
    if (!ready) return;
    refresh();
    subscribe([ticker], []);
    let minute = -1;
    return onMessage((m) => {
      if (m.type === "reconnected") refresh();
      if (m.ticker !== ticker) return;
      if (m.type === "tick") {
        // trades arrive every second: patch the price, and refetch the bars once a minute
        const price = m.price as number;
        setQuote((q) => q && { ...q, price, change: price - q.prev_close, change_pct: price / q.prev_close - 1, source: String(m.source), feed: undefined });
        if (m.minute !== minute) refresh();
        minute = m.minute as number;
      }
      if (m.type === "forecast") setEod(m.forecast as Forecast);
    });
  }, [ticker, ready, refresh, subscribe, onMessage, day, apiDown]);

  useEffect(() => {
    if (!ready) return;
    get<Forecast>(`/forecast/${ticker}?horizon=eod&model=ensemble`).then((f) => { if (shown.current === ticker) setEod(f); }).catch(() => undefined);
  }, [ticker, ready, day, apiDown]);

  useEffect(() => {
    setFc(null);
    if (!ready || !day) return; // the clock decides which horizon is shown first
    let stale = false; // a slow answer to an earlier choice must not replace the current one
    get<Forecast>(`/forecast/${ticker}?horizon=${horizon}&model=${model}`)
      .then((f) => {
        if (stale) return;
        setFc(f);
        setErr(null);
      })
      .catch((e) => { if (!stale) setErr(String(e.message ?? e)); });
    return () => { stale = true; };
  }, [ticker, ready, horizon, model, eod?.minute, day, apiDown]);

  const hist = useMemo<EChartsOption | null>(() => {
    if (!fc) return null;
    const { edges, counts } = fc.histogram;
    const mids = counts.map((_, i) => (edges[i] + edges[i + 1]) / 2);
    const total = counts.reduce((a, b) => a + b, 0);
    return {
      tooltip: { trigger: "axis", valueFormatter: (v) => pct(Number(v), 2) },
      xAxis: { type: "value", min: edges[0], max: edges[edges.length - 1], axisLabel: { showMinLabel: false, showMaxLabel: false, formatter: (v: number) => v.toFixed(0) } },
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
      { name, type: "line" as const, stack: name, data: fc.fan.map((f) => (f[hi] as number) - (f[lo] as number)), lineStyle: { opacity: 0 }, symbol: "none", areaStyle: { color: `rgba(157,178,255,${a})` } },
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

  const steps = useMemo(() => (fc ? stepVariances(fc.fan) : []), [fc]);
  const lo = fc?.price_quantiles["q0.05"];
  const hi = fc?.price_quantiles["q0.95"];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <div>
          <TickerPicker key={ticker} ticker={ticker} universe={universe} onPick={(t) => router.push(`/stock/${t}`)} />
        </div>
        {quote ? (
          <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <Flash value={quote.price} className="text-4xl font-semibold tracking-tight">{usd(quote.price)}</Flash>
            <Change value={quote.change} pctValue={quote.change_pct} />
            <span className="text-xs text-muted">vs previous close {usd(quote.prev_close)} - {quote.source}</span>
          </div>
        ) : !tk || ready ? (
          <Skeleton className="h-9 w-72" />
        ) : null}
        <div className="ml-auto flex flex-wrap gap-2">
          <Tabs label="Forecast horizon" value={horizon} options={over ? HORIZONS.filter((h) => h.value !== "eod") : HORIZONS} onChange={setPicked} />
          <label className="sr-only" htmlFor="model">Model</label>
          <select id="model" value={model} onChange={(e) => setModel(e.target.value)} className="field !w-auto text-sm">
            {MODELS.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
          </select>
        </div>
      </div>

      {err && <ErrorNote text={err} />}
      {quote?.feed?.stale && <div role="status" className="rounded-lg border border-gold/40 bg-gold/10 p-3 text-sm text-gold">{quote.feed.reason}</div>}
      {tk && !ready && (
        <Card>
          {tk.state === "preparing" ? (
            <p role="status" className="text-sm">Getting two years of {ticker} prices. This happens once per stock and takes about a minute.</p>
          ) : (
            <p className="text-sm">{tk.detail ?? `${ticker} is not ready.`} <Link className="text-accent hover:underline" href="/stock/SPY">Go to SPY</Link></p>
          )}
        </Card>
      )}
      {(!tk || ready) && <>

      {fc && lo && hi && (
        <p className="text-xl leading-snug sm:text-2xl">
          The model expects {ticker} between <span className="num text-accent">{usd(lo)}</span> and <span className="num text-accent">{usd(hi)}</span> at {HORIZON_TEXT[horizon]}, nine times in ten.
        </p>
      )}

      <Card
        title={over ? `${ticker} on ${session || day}: the session is over` : `Where ${ticker} may close today`}
        info="Line: today's 1-minute prices. Dashed lines: 5, 25, 50, 75 and 95% quantiles of the simulated price from now to the close (ensemble, zero drift). Rest-of-day variance = the day's open-to-close forecast times the usual share of variance still to come, adjusted by how volatile the day has been so far."
      >
        {session ? <PriceChart bars={bars} height={440} fan={over ? null : eod?.fan ?? null} session={session} minutes={status?.session_minutes} /> : <Skeleton className="h-[440px]" />}
      </Card>

      {fc ? (
        <>
          <div className="stats grid-cols-1 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label={`P(up by ${HORIZON_TEXT[horizon]})`} value={pct(fc.p_up)} sub={`+/- ${pct(fc.numerical_se.p_up ?? 0, 2)} simulation, +/- ${pct(fc.model_spread.p_up ?? 0, 1)} between models`}
              info="Share of simulated prices above the current price. Zero drift, so this is near 50%: heavy tails and the median shift move it slightly." />
            <Stat label="Expected range (90%)" value={lo && hi ? `${usd(lo)} - ${usd(hi)}` : "-"} sub={lo && hi ? `${pct(lo / fc.price - 1)} to +${pct(hi / fc.price - 1)}` : undefined}
              info="5% and 95% quantiles of the simulated price at the horizon." />
            <Stat label="VaR / ES 95% (per share)" value={`${usd(fc.var95_usd_per_share)} / ${usd(fc.es95_usd_per_share)}`} sub="loss not exceeded 95% of the time / average loss beyond it"
              info="Value at risk and expected shortfall of one share over the horizon, from the simulated distribution." />
            <Stat label="Forecast volatility" value={pct(fc.stats.sigma, 2)} sub={`to ${HORIZON_TEXT[horizon]}${vix ? `; VIX implies ${pct(vix.implied_daily_move, 2)} a day for the S&P 500` : ""}`}
              info="Standard deviation of the simulated log return to the horizon." />
          </div>
          <p className="!mt-3 text-sm text-muted">
            How far off can the 5% and 95% prices be? Simulation error <span className="num text-text">+/- {usd(fc.error_badge.simulation_error_usd, 3)}</span>,
            model uncertainty <span className="num text-text">+/- {usd(fc.error_badge.model_uncertainty_usd)}</span>. From {fc.n_draws.toLocaleString()} draws at {clock(fc.minute)} on {fc.session}.
          </p>
        </>
      ) : (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-28" />)}</div>
      )}

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title={`Simulated paths to ${HORIZON_TEXT[horizon]}`} info="1,000 illustrative paths drawn with the forecast's variance over time; they collapse into the 5-95% fan. The statistics above come from the API's 8,192+ draws.">
          <div className="mb-2 flex justify-end">
            <button onClick={() => setRun((r) => r + 1)} className="btn text-sm">
              Run 1,000 paths
            </button>
          </div>
          {fc ? (
            <PathRain key={`${fc.horizon}-${fc.model}`} S0={fc.price} stepVar={steps} n={1000} height={300} runKey={run}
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

      {ready && <YesterdayCard ticker={ticker} />}
      {ready && <OptionsCard ticker={ticker} />}

      {fc && fc.notes.length > 0 && (
        <ul className="space-y-1 text-xs text-muted">
          {fc.notes.map((n) => <li key={n}>Note: {n}</li>)}
          <li>Model weights: {Object.entries(fc.weights).map(([k, v]) => `${k} ${pct(v, 0)}`).join(", ")}</li>
        </ul>
      )}
      </>}
    </div>
  );
}

function TickerPicker({ ticker, universe, onPick }: { ticker: string; universe: { ready: string[]; all: string[] }; onPick: (t: string) => void }) {
  const [text, setText] = useState(ticker);
  const go = (v: string) => {
    const t = v.trim().toUpperCase().replace(".", "-");
    if (/^[A-Z]{1,5}(-[A-Z])?$/.test(t) && t !== ticker) onPick(t);
    else setText(ticker);
  };
  return (
    <form onSubmit={(e) => { e.preventDefault(); go(text); }}>
      <label className="mb-1 block text-xs text-muted" htmlFor="tk">Any S&P 500 stock</label>
      <input id="tk" list="tickers" value={text} autoComplete="off" spellCheck={false}
        onFocus={() => setText("")}
        onBlur={() => setText((t) => t || ticker)}
        onChange={(e) => {
          const v = e.target.value.toUpperCase();
          setText(v);
          // picking from the list fires one change with the whole symbol; typing is confirmed with Enter
          if (!(e.nativeEvent as InputEvent).inputType?.startsWith("insertText") && universe.all.includes(v)) go(v);
        }}
        className="display field !w-36 !text-2xl" />
      <datalist id="tickers">
        {universe.all.map((t) => <option key={t} value={t}>{universe.ready.includes(t) ? "ready" : "loads on first use"}</option>)}
      </datalist>
    </form>
  );
}
