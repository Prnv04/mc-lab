"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { AnimatePresence, motion } from "framer-motion";
import { AdvisorSummary, Bar, clock, del, get, Holding, post, put, Quote, Recommendation, signed, usd } from "@/lib/api";
import { useMarket } from "@/components/market-context";
import { EChart } from "@/components/echart";
import { OutlookChart, ReplayDay } from "@/components/advisor-extras";
import { loadPrefs } from "@/lib/prefs";
import { Card, ErrorNote, Flash, Info, Skeleton } from "@/components/ui";

type Form = {
  ticker: string;
  shares: number;
  budget_usd: number | "";
  interval_min: number;
  eod_mode: "hold" | "flat";
  flat_target: "zero" | "initial";
  risk: "low" | "medium" | "high";
};

const DEFAULT: Form = { ticker: "SPY", shares: 100, budget_usd: 10000, interval_min: 5, eod_mode: "hold", flat_target: "zero", risk: "medium" };

/** 90% interval text; when it is narrower than a cent (common with zero drift, where the martingale control
 * variate leaves almost no simulation noise) say so instead of printing two identical numbers. */
function ciText(lo: number | undefined, hi: number | undefined, short = false): string {
  if (lo == null || hi == null) return short ? "" : "90% CI n/a";
  if (hi - lo < 0.01) return short ? "(+/- <0.01)" : "90% CI: simulation error < $0.01";
  return `${short ? "" : "90% CI "}[${signed(lo, 2)}, ${signed(hi, 2)}]`;
}

export default function AdvisorPage() {
  const { status, apiDown, subscribe, onMessage, setGlow } = useMarket();
  const [universe, setUniverse] = useState<string[]>(["SPY"]);
  const [form, setForm] = useState<Form>(DEFAULT);
  const [sessions, setSessions] = useState<AdvisorSummary[]>([]);
  const [recs, setRecs] = useState<Record<string, Recommendation[]>>({});
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const [holdings, setHoldings] = useState<Holding[]>([]);
  const day = status?.session;

  useEffect(() => {
    if (apiDown) return;
    loadPrefs().then((p) => setForm((f) => ({ ...f, ...p }))).catch(() => undefined);
    get<Holding[]>("/holdings").then(setHoldings).catch(() => undefined);
  }, [apiDown]);

  // Sessions run on the server: show them again after a page reload.
  useEffect(() => {
    if (apiDown || !day) return;
    get<AdvisorSummary[]>("/advisor/sessions").then((list) => {
      setSessions(list);
      setRecs(Object.fromEntries(list.map((s) => [s.session_id, s.history])));
    }).catch(() => undefined);
  }, [apiDown, day]);

  // Refetch when the API comes back (the page may load while the API is still starting).
  useEffect(() => {
    if (apiDown) return;
    get<{ with_intraday_data: string[] }>("/universe").then((u) => setUniverse(u.with_intraday_data)).catch(() => undefined);
  }, [apiDown]);

  const addRec = useCallback((r: Recommendation) => {
    setRecs((old) => {
      const list = old[r.session_id] ?? [];
      const last = list[list.length - 1];
      if (last && last.label === r.label && (last.minute === r.minute || r.label === "PAUSED")) return old;
      return { ...old, [r.session_id]: [...list, r] };
    });
  }, []);

  useEffect(() => {
    subscribe(Array.from(new Set(sessions.map((s) => String(s.settings.ticker)))), sessions.map((s) => s.session_id));
  }, [sessions, subscribe]);

  useEffect(() => onMessage((m) => {
    if (m.type === "recommendation") addRec(m.recommendation as Recommendation);
  }), [onMessage, addRec]);

  const stop = (id: string) => {
    del(`/advisor/${id}`).catch(() => undefined);
    setSessions((old) => old.filter((s) => s.session_id !== id));
  };

  const correct = async (id: string, shares: number) => {
    await put<AdvisorSummary>(`/advisor/${id}/holdings`, { shares });
    await get<Recommendation>(`/advisor/${id}/recommendation`); // near the close a flat plan works its final trade out again
    const s = await get<AdvisorSummary>(`/advisor/${id}`);
    setRecs((old) => ({ ...old, [id]: s.history }));
    setSessions((old) => old.map((x) => (x.session_id === id ? s : x)));
  };

  const start = async (e: React.FormEvent) => {
    e.preventDefault();
    if (form.budget_usd === "") {
      setErr("Max buy budget is required (0 means the advisor can only hold or sell).");
      return;
    }
    setBusy(true);
    setErr(null);
    try {
      const s = await post<AdvisorSummary>("/advisor/session", form);
      setSessions((old) => [s, ...old]);
      const { ticker, ...rest } = form;
      put<Holding>(`/holdings/${ticker}`, rest)
        .then((h) => setHoldings((old) => [...old.filter((x) => x.ticker !== h.ticker), h].sort((a, b) => a.ticker.localeCompare(b.ticker))))
        .catch(() => undefined);
      const r = await get<Recommendation>(`/advisor/${s.session_id}/recommendation`);
      addRec(r);
    } catch (e) {
      setErr(String((e as Error).message ?? e));
    } finally {
      setBusy(false);
    }
  };

  const set = <K extends keyof Form>(k: K, v: Form[K]) => setForm((f) => ({ ...f, [k]: v }));

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Advisor</h1>
        <p className="mt-1 max-w-3xl text-sm text-muted">
          Suggestions only: nothing is ever sent to a broker. Each interval the advisor compares every allowed trade
          on the same simulated paths. It suggests one only if trading now beats waiting, and if the plan for the rest
          of the day beats holding to the close by more than $1, counting both costs and risk. The plan often sells in several small steps. Suggested buys never exceed your max buy budget, costs included. The session assumes you
          follow the advice; if you did something else, enter the shares you really hold on its card.
          {status?.mode === "replay" && " Replay Mode: the day is replayed from stored 1-minute bars; use the controls at the top to change speed."}
        </p>
      </div>

      <ReplayDay onChanged={() => { setSessions([]); setRecs({}); }} />

      {status?.mode === "live" && status.nyse && !status.nyse.open && (
        <div role="status" className="rounded-lg border border-border bg-surface p-3 text-sm text-muted">
          The market is closed, so there is nothing to advise on. Start a session after the next open.
        </div>
      )}

      <Card title="Holding and settings">
        {holdings.length > 0 && (
          <div className="mb-4 flex flex-wrap items-center gap-2 text-sm">
            <span className="text-xs text-muted">Saved holdings:</span>
            {holdings.map((h) => (
              <span key={h.ticker} className="flex items-center overflow-hidden rounded-md border border-border bg-surface-2">
                <button className="num px-2 py-1 hover:bg-border" onClick={() => setForm(h)} title="Fill the form with this holding">{h.ticker} {h.shares}</button>
                <button className="border-l border-border px-2 py-1 text-muted hover:bg-border hover:text-text" aria-label={`Forget ${h.ticker}`}
                  onClick={() => del(`/holdings/${h.ticker}`).then(() => setHoldings((old) => old.filter((x) => x.ticker !== h.ticker))).catch(() => undefined)}>x</button>
              </span>
            ))}
          </div>
        )}
        <form onSubmit={start} className="grid gap-3 text-sm sm:grid-cols-2 lg:grid-cols-4">
          <Field label="Ticker">
            <select value={form.ticker} onChange={(e) => set("ticker", e.target.value)} className="input">
              {universe.map((t) => <option key={t}>{t}</option>)}
            </select>
          </Field>
          <Field label="Shares held now">
            <input type="number" min={0} step={1} value={form.shares} onChange={(e) => set("shares", Math.max(0, Math.floor(+e.target.value)))} className="input num" required />
          </Field>
          <Field label="Max buy budget (USD)" info="Hard cap on the total cost of suggested buys during the session, including estimated spread and impact. 0 means hold or sell only. Sales do not refill it.">
            <input type="number" min={0} step={100} value={form.budget_usd} onChange={(e) => set("budget_usd", e.target.value === "" ? "" : Math.max(0, +e.target.value))} className="input num" required />
          </Field>
          <Field label="Decision interval">
            <select value={form.interval_min} onChange={(e) => set("interval_min", +e.target.value)} className="input">
              {[1, 2, 3, 4, 5].map((m) => <option key={m} value={m}>{m} min</option>)}
            </select>
          </Field>
          <Field label="End of day" info="Hold: keep the shares overnight. Flat: be at the target (0 or the starting shares) by the close. In the last interval the app suggests whatever trade is still needed to get there, within your buy budget.">
            <select value={form.eod_mode} onChange={(e) => set("eod_mode", e.target.value as Form["eod_mode"])} className="input">
              <option value="hold">Hold overnight</option>
              <option value="flat">Flat by the close</option>
            </select>
          </Field>
          {form.eod_mode === "flat" && (
            <Field label="Flat target">
              <select value={form.flat_target} onChange={(e) => set("flat_target", e.target.value as Form["flat_target"])} className="input">
                <option value="zero">0 shares</option>
                <option value="initial">Starting shares</option>
              </select>
            </Field>
          )}
          <Field label="Risk aversion" info="How much end-of-day P&L variance you give up for lower costs. Medium halves the variance of holding in the reference test.">
            <select value={form.risk} onChange={(e) => set("risk", e.target.value as Form["risk"])} className="input">
              <option value="low">Low</option>
              <option value="medium">Medium</option>
              <option value="high">High</option>
            </select>
          </Field>
          <Field label="Allow short selling">
            <label className="flex items-center gap-2 py-1.5 text-muted">
              <input type="checkbox" disabled checked={false} readOnly /> Off (not supported yet)
            </label>
          </Field>
          <div className="flex items-end sm:col-span-2 lg:col-span-4">
            <button type="submit" disabled={busy} className="rounded-md bg-accent px-4 py-2 font-medium text-bg disabled:opacity-50">
              {busy ? "Solving the day's policy..." : "Start advising"}
            </button>
            <span className="ml-3 text-xs text-muted">Solving takes a few seconds: an exact dynamic program for the whole day.</span>
          </div>
        </form>
        {err && <div className="mt-3"><ErrorNote text={err} /></div>}
      </Card>

      <AnimatePresence>
        {sessions.map((s) => (
          <motion.div key={s.session_id} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
            <HoldingCard summary={s} recs={recs[s.session_id] ?? []} setGlow={setGlow} onStop={() => stop(s.session_id)} onCorrect={(n) => correct(s.session_id, n)} />
          </motion.div>
        ))}
      </AnimatePresence>

      <style>{`.input{width:100%;border-radius:.375rem;border:1px solid var(--color-border);background:var(--color-surface-2);padding:.4rem .5rem}`}</style>
    </div>
  );
}

function Field({ label, info, children }: { label: string; info?: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1 flex items-center gap-2 text-xs text-muted">{label}{info && <Info text={info} />}</span>
      {children}
    </label>
  );
}

/** The advisor assumes its advice was followed; this is where the user says what they really hold. */
function RealHolding({ held, onSave }: { held: number; onSave: (shares: number) => Promise<void> }) {
  const [text, setText] = useState<string | null>(null); // null: closed
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  if (text === null) {
    return <button onClick={() => { setText(String(held)); setErr(null); }} className="rounded-md bg-surface-2 px-2 py-1 text-xs text-muted hover:bg-border hover:text-text">I hold a different number</button>;
  }
  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!/^\d+$/.test(text.trim())) return setErr("Enter a whole number of shares, 0 or more.");
    setBusy(true);
    try {
      await onSave(Number(text));
      setText(null);
    } catch (x) {
      setErr(String((x as Error).message ?? x));
    } finally {
      setBusy(false);
    }
  };
  return (
    <form onSubmit={save} className="space-y-2 rounded-md border border-border p-3 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        <label className="flex items-center gap-2 text-muted">Shares I hold now
          <input autoFocus inputMode="numeric" value={text} onChange={(e) => setText(e.target.value)} className="num w-24 rounded-md border border-border bg-surface-2 px-2 py-1 text-text" />
        </label>
        <button type="submit" disabled={busy} className="rounded-md bg-accent px-2 py-1 font-medium text-bg disabled:opacity-50">{busy ? "Saving..." : "Save"}</button>
        <button type="button" onClick={() => setText(null)} className="rounded-md bg-surface-2 px-2 py-1 text-muted hover:bg-border hover:text-text">Cancel</button>
      </div>
      <p className="text-muted">The next suggestion starts from this number. The buy budget does not change: it counts the buys suggested so far, followed or not.</p>
      {err && <ErrorNote text={err} />}
    </form>
  );
}

function HoldingCard({ summary, recs, setGlow, onStop, onCorrect }: { summary: AdvisorSummary; recs: Recommendation[]; setGlow: (x: number | null) => void; onStop: () => void; onCorrect: (shares: number) => Promise<void> }) {
  const { status } = useMarket();
  const ticker = String(summary.settings.ticker);
  const dt = Number(summary.settings.interval_min);
  const rec = recs[recs.length - 1];
  const [bars, setBars] = useState<Bar[]>([]);
  const [quote, setQuote] = useState<Quote | null>(null);

  useEffect(() => {
    get<{ bars: Bar[] }>(`/bars/${ticker}`).then((b) => setBars(b.bars)).catch(() => undefined);
    get<Quote>(`/quote/${ticker}`).then((q) => {
      setQuote(q);
      setGlow(q.change_pct);
    }).catch(() => undefined);
  }, [ticker, rec?.minute, setGlow]);

  const minute = status?.minute ?? 0;
  const nextMin = Math.max(0, (Math.floor(minute / dt) + 1) * dt - minute);
  const speed = status?.replay?.speed ?? 1;
  const secs = status?.replay?.paused ? null : Math.round((nextMin * 60) / (status?.mode === "replay" ? speed : 1));

  const qNow = rec?.q_after ?? rec?.q ?? summary.q;
  const left = rec?.budget_left_after ?? rec?.budget_left ?? summary.budget_left;
  const used = summary.budget_max - left;
  const usedPct = summary.budget_max > 0 ? used / summary.budget_max : 0;

  const timeline = useMemo<EChartsOption | null>(() => {
    if (!bars.length) return null;
    const trades = recs.filter((r) => r.label === "BUY" || r.label === "SELL");
    const marks = trades.map((r, i) => ({
      name: r.label,
      coord: [clock(r.minute), r.price],
      value: `${r.label} ${r.shares}`,
      symbolRotate: r.label === "BUY" ? 0 : 180,
      symbolOffset: [0, r.label === "BUY" ? 9 : -9],
      itemStyle: { color: r.label === "BUY" ? "#16a34a" : "#dc2626" },
      // the plan can trade every few minutes, so only the latest trade is named; the table lists them all
      label: { show: i === trades.length - 1, position: r.label === "BUY" ? "bottom" as const : "top" as const },
    }));
    const holds = recs.filter((r) => r.label === "HOLD").map((r) => [clock(r.minute), r.price]);
    return {
      legend: { show: false },
      grid: { left: 56, right: 44, top: 30, bottom: 36 },
      xAxis: { type: "category", data: bars.map((b) => clock(b.minute + 1)), boundaryGap: false, axisLabel: { interval: 59 } },
      yAxis: { type: "value", scale: true },
      series: [
        {
          type: "line", data: bars.map((b) => b.close), symbol: "none", lineStyle: { color: "#e6edf3", width: 1.5 }, name: ticker,
          markPoint: { symbol: "triangle", symbolSize: 10, label: { fontSize: 11, color: "#e6edf3" }, data: marks },
        },
        { type: "scatter", data: holds, symbolSize: 5, itemStyle: { color: "#8b98a5" }, name: "HOLD" },
      ],
    };
  }, [bars, recs, ticker]);

  const pill = rec?.label ?? "HOLD";
  const pillCls = pill === "BUY" ? "bg-up/20 text-up-soft border-up/50" : pill === "SELL" ? "bg-down/20 text-down-soft border-down/50" : pill === "PAUSED" ? "bg-gold/10 text-gold border-gold/40" : "bg-surface-2 text-text border-border";

  return (
    <section className="card p-5" aria-label={`Advice for ${ticker}`}>
      <div className="grid gap-5 lg:grid-cols-[1.1fr_2fr]">
        <div className="min-w-0 space-y-4">
          <div className="flex items-baseline justify-between">
            <h2 className="text-lg font-semibold">{ticker} <button onClick={onStop} className="ml-2 rounded-md bg-surface-2 px-2 py-0.5 align-middle text-xs font-normal text-muted hover:bg-border hover:text-text">{rec?.label === "CLOSED" ? "Remove" : "Stop"}</button></h2>
            <span className="num text-sm text-muted">
              {quote ? <Flash value={quote.price}>{usd(quote.price)}</Flash> : "-"} {quote && <span className={quote.change >= 0 ? "text-up-soft" : "text-down-soft"}>{quote.change >= 0 ? "▲ +" : "▼ "}{(100 * quote.change_pct).toFixed(2)}%</span>}
            </span>
          </div>
          {rec ? (
            <>
              <motion.div key={`${rec.minute}-${rec.label}`} initial={{ scale: 0.96, opacity: 0.4 }} animate={{ scale: 1, opacity: 1 }}
                className={`num rounded-2xl border px-5 py-4 text-center text-4xl font-bold tracking-wide ${pillCls}`} aria-live="polite">
                {pill === "BUY" ? `BUY ${rec.shares}` : pill === "SELL" ? `SELL ${rec.shares}` : pill}
              </motion.div>
              {rec.day_gain != null && (
                <div className="text-sm">
                  <div className="flex items-center gap-2 text-xs text-muted">{summary.settings.eod_mode === "flat" ? "Plan vs waiting for the final trade, risk-adjusted" : "Plan vs holding to the close, risk-adjusted"}<Info text="Trading now and then following the plan, against never trading again today. The value of lower end-of-day risk, in dollars at your risk setting, minus trading costs. It is not expected profit: with no view on direction, selling costs a little on average and narrows the range of outcomes." /></div>
                  <div className="num text-lg">
                    {signed(rec.day_gain, 2, " USD")}{" "}
                    <span className="text-sm text-muted">{ciText(rec.day_gain_lo, rec.day_gain_hi)}</span>
                  </div>
                  {!!rec.shares && rec.gain != null && <div className="num text-xs text-muted">This trade alone, vs waiting {dt} min: {signed(rec.gain, 2, " USD")}</div>}
                  <div className="text-xs text-muted">Not expected profit. The interval covers simulation error only, not model error (volatility, costs).</div>
                </div>
              )}
              <p className="text-sm"><span className="text-muted">Why: </span>{rec.reason}</p>
            </>
          ) : (
            <Skeleton className="h-20" />
          )}

          <div>
            <div className="mb-1 flex justify-between text-xs text-muted">
              <span>Budget used</span>
              <span className="num">{usd(used, 0)} / {usd(summary.budget_max, 0)}</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-surface-2" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(100 * usedPct)} aria-label="Budget used">
              <div className="h-full rounded-full bg-gold transition-all" style={{ width: `${Math.min(100, 100 * usedPct)}%` }} />
            </div>
          </div>

          <dl className="num grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
            <dt className="text-muted">{rec?.corrected ? "Shares (as you entered)" : "Shares (after advice)"}</dt><dd className="text-right">{qNow}</dd>
            <dt className="text-muted">Next update</dt>
            <dd className="text-right">{rec?.label === "CLOSED" ? "session over" : rec?.label === "PAUSED" ? "when prices are current" : secs == null ? "paused" : `in ${secs}s (${nextMin.toFixed(1)} min of session)`}</dd>
            <dt className="text-muted">Advice at</dt><dd className="text-right">{rec ? clock(rec.minute) : "-"} ({summary.mode})</dd>
            <dt className="text-muted">Price used</dt><dd className="text-right">{rec ? usd(rec.price) : "-"}</dd>
            <dt className="text-muted">Half-spread estimate</dt><dd className="text-right">{summary.half_spread_bp.toFixed(2)} bp</dd>
            <dt className="text-muted">Max per trade</dt><dd className="text-right">{summary.cap.toLocaleString()} shares{(summary.lot ?? 1) > 1 ? `, in lots of ${summary.lot}` : ""}</dd>
            {rec?.cost != null && (<><dt className="text-muted">Est. cost of this trade</dt><dd className="text-right">{usd(rec.cost)}</dd></>)}
          </dl>
          {rec && rec.label !== "CLOSED" && <RealHolding held={qNow} onSave={onCorrect} />}
          <p className="text-[11px] text-muted">{rec?.inputs ? `Data: ${rec.inputs.data}. Drift: ${rec.inputs.drift}.` : ""} {rec?.disclaimer}</p>
        </div>
        <div className="min-w-0">
          <h3 className="mb-2 text-sm text-muted">Suggestions against the price</h3>
          {timeline ? <EChart option={timeline} height={300} label={`Price of ${ticker} today with the advisor's buy and sell suggestions marked`} /> : <Skeleton className="h-[300px]" />}
          <div className="mt-3 max-h-48 overflow-auto">
            <table className="num w-full text-xs [&_td]:pr-3 [&_th]:pr-3">
              <thead className="sticky top-0 bg-surface text-muted">
                <tr className="text-left"><th className="py-1 font-normal">Time</th><th className="font-normal">Advice</th><th className="font-normal">Price</th><th className="font-normal">Plan vs holding (90% CI)</th><th className="font-normal">Budget left</th></tr>
              </thead>
              <tbody>
                {[...recs].reverse().map((r, i) => (
                  <tr key={i} className="border-t border-border/50">
                    <td className="py-1">{clock(r.minute)}</td>
                    <td className={r.label === "BUY" ? "text-up-soft" : r.label === "SELL" ? "text-down-soft" : "text-muted"}>{r.label}{r.shares ? ` ${r.shares}` : ""}</td>
                    <td>{usd(r.price)}</td>
                    <td>{r.day_gain != null ? `${signed(r.day_gain, 2)} ${ciText(r.day_gain_lo, r.day_gain_hi, true)}` : "-"}</td>
                    <td>{usd(r.budget_left_after ?? r.budget_left, 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <OutlookChart sessionId={summary.session_id} stamp={rec ? `${rec.minute}-${qNow}` : undefined} closed={rec?.label === "CLOSED" || rec?.label === "PAUSED"} />
        </div>
      </div>
    </section>
  );
}
