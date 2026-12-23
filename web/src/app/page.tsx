"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { Forecast, get, Quote, usd } from "@/lib/api";
import { stepVariances } from "@/lib/fan";
import { useMarket } from "@/components/market-context";
import { AdviceDiagram, PathsDiagram, VarianceDiagram } from "@/components/how-diagrams";
import { PathRain } from "@/components/path-rain";
import { Change, Flash, Skeleton, Stat } from "@/components/ui";

const HERO = "SPY";

export default function Home() {
  const { setGlow, status, apiDown, subscribe, onMessage } = useMarket();
  const [q, setQ] = useState<Quote | null>(null);
  const [fc, setFc] = useState<Forecast | null>(null);
  const day = status?.session;
  const late = !!status && status.minute >= status.session_minutes - 15; // too little of today left to draw

  useEffect(() => {
    if (apiDown || !day) return;
    let stale = false;
    const load = () => get<Quote>(`/quote/${HERO}`).then((x) => {
      if (stale) return;
      setQ(x);
      setGlow(x.change_pct);
    }).catch(() => undefined);
    load();
    get<Forecast>(`/forecast/${HERO}?horizon=${late ? "1w" : "eod"}`).then((f) => { if (!stale) setFc(f); }).catch(() => undefined);
    subscribe([HERO], []);
    const off = onMessage((m) => {
      if (m.type !== "tick" || m.ticker !== HERO) return;
      const price = m.price as number;
      setQ((o) => o && { ...o, price, change: price - o.prev_close, change_pct: price / o.prev_close - 1 });
    });
    return () => { stale = true; off(); };
  }, [setGlow, late, day, apiDown, subscribe, onMessage]);

  const steps = useMemo(() => (fc ? stepVariances(fc.fan) : []), [fc]);
  const lo = fc?.price_quantiles["q0.05"];
  const hi = fc?.price_quantiles["q0.95"];

  return (
    <div className="space-y-20">
      <section>
        <div className="grid items-end gap-x-12 gap-y-6 lg:grid-cols-[1.5fr_1fr]">
          <h1 className="display text-[2.1rem] sm:text-5xl xl:text-[3.6rem]">
            {lo && hi
              ? late ? `${HERO} is likely to be between ${usd(lo, 0)} and ${usd(hi, 0)} a week from now.` : `${HERO} is likely to close between ${usd(lo, 0)} and ${usd(hi, 0)} today.`
              : "Where a stock may close today, and what to do about it."}
          </h1>
          <div className="space-y-5">
            <p className="leading-relaxed text-muted">
              That range comes from thousands of simulated prices and should hold nine times in ten. MonteCarlo Lab
              does this for any S&P 500 stock, and its reinforcement-learning advisor uses the same simulations to
              suggest when to buy, sell or hold.
            </p>
            <div className="flex flex-wrap gap-3">
              <Link href={`/stock/${HERO}`} className="btn btn-primary">Open the {HERO} forecast</Link>
              <Link href="/advisor" className="btn px-4 py-2">Get advice on a holding</Link>
            </div>
          </div>
        </div>

        <div className="mt-8">
          {fc ? (
            <PathRain S0={fc.price} stepVar={steps} n={400} height={400}
              label={`Animation of 400 simulated ${HERO} price paths that settle into 5 to 95 percent bands, with the number of paths landing at each price on the right`} />
          ) : (
            <Skeleton className="h-[400px]" />
          )}
          <p className="mt-2 text-xs text-muted">
            400 illustrative paths from the current price to {late ? "one week ahead" : "the close"}; the bars on the right count where they land. The figures below use {fc ? fc.n_draws.toLocaleString() : "thousands of"} draws.
          </p>
        </div>

        <div className="stats mt-6 grid-cols-1 sm:grid-cols-2 lg:grid-cols-4">
          <Stat label={`${HERO} now`} value={q ? <Flash value={q.price}>{usd(q.price)}</Flash> : "-"} sub={q && <Change value={q.change} pctValue={q.change_pct} />} />
          <Stat label="90% range" value={lo && hi ? `${usd(lo)} - ${usd(hi)}` : "-"} sub={late ? "in one week" : "at today's close"} />
          <Stat label="Simulation error" value={fc ? `+/- ${usd(fc.error_badge.simulation_error_usd, 3)}` : "-"} sub="from using a finite number of paths" />
          <Stat label="Model uncertainty" value={fc ? `+/- ${usd(fc.error_badge.model_uncertainty_usd)}` : "-"} sub="how far the models disagree" />
        </div>
      </section>

      <section aria-labelledby="how">
        <h2 id="how" className="display text-3xl">How it works</h2>
        <div className="mt-8 grid gap-x-12 gap-y-12 md:grid-cols-3">
          <Step title="Simulate the price" art={<PathsDiagram />} href={`/stock/${HERO}`} link="See a forecast">
            Models fitted to past data estimate how much the price moves, not which way. Thousands of paths with that
            much movement show where it may end: today, in a week or in a month.
          </Step>
          <Step title="Cut the noise" art={<VarianceDiagram />} href="/lab" link="Race the methods">
            Plain Monte Carlo needs 100 times more paths for 10 times less error. Variance reduction gets there far more
            cheaply, for the forecasts and for the learning agent.
          </Step>
          <Step title="Advise, within your budget" art={<AdviceDiagram />} href="/advisor" link="Start the advisor">
            The advisor weighs trading costs against end-of-day risk. It suggests a trade only when it beats waiting and
            the day&apos;s plan beats holding. Suggested buys never exceed your budget.
          </Step>
        </div>
      </section>
    </div>
  );
}

function Step({ title, art, href, link, children }: { title: string; art: React.ReactNode; href: string; link: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col">
      <div className="mb-5 border-b border-line pb-5">{art}</div>
      <h3 className="mb-2 text-lg font-semibold">{title}</h3>
      <p className="mb-4 leading-relaxed text-muted">{children}</p>
      <Link href={href} className="mt-auto font-medium text-accent underline-offset-4 hover:underline">{link}</Link>
    </div>
  );
}
