"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Forecast, get, Quote, usd } from "@/lib/api";
import { stepVariances } from "@/lib/fan";
import { useMarket } from "@/components/market-context";
import { AdviceDiagram, PathsDiagram, VarianceDiagram } from "@/components/how-diagrams";
import { PathRain } from "@/components/path-rain";
import { Change, Skeleton } from "@/components/ui";

const HERO = "SPY";

export default function Home() {
  const { setGlow, status } = useMarket();
  const [q, setQ] = useState<Quote | null>(null);
  const [fc, setFc] = useState<Forecast | null>(null);
  const late = (status?.minute ?? 0) >= 375;

  useEffect(() => {
    get<Quote>(`/quote/${HERO}`).then((x) => {
      setQ(x);
      setGlow(x.change_pct);
    }).catch(() => undefined);
    get<Forecast>(`/forecast/${HERO}?horizon=${late ? "1w" : "eod"}&n=4096`).then(setFc).catch(() => undefined);
  }, [setGlow, late]);

  return (
    <div className="space-y-16">
      <section className="grid items-center gap-8 lg:grid-cols-[1fr_1.2fr]">
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6 }}>
          <p className="mb-3 text-xs font-medium uppercase tracking-[0.2em] text-accent">Monte Carlo + reinforcement learning</p>
          <h1 className="mb-5 text-4xl font-semibold leading-tight tracking-tight md:text-5xl">
            Where a stock may close today, and what to do about it.
          </h1>
          <p className="max-w-xl text-lg leading-relaxed text-muted">
            MonteCarlo Lab simulates thousands of possible price paths, using variance-reduction methods so each
            forecast needs far fewer of them. A reinforcement-learning advisor uses the same simulator to suggest when
            to buy, sell or hold, and never spends more than your buy budget. Every number shows its simulation error
            and its model uncertainty separately, and the app never places an order.
          </p>
          {q && (
            <p className="mt-6 text-sm text-muted">
              {HERO} <span className="num text-text">{usd(q.price)}</span> <Change value={q.change} pctValue={q.change_pct} />
            </p>
          )}
        </motion.div>
        <div className="card overflow-hidden p-3">
          <div className="mb-2 flex items-center justify-between px-1 text-xs text-muted">
            <span>{HERO}: 300 simulated paths to {late ? "one week ahead" : "the close"}</span>
            <span>illustration; forecasts use 8,192+ draws</span>
          </div>
          {fc ? (
            <PathRain
              S0={fc.price}
              stepVar={stepVariances(fc.fan)}
              n={300}
              height={340}
              label={`Animation of 300 simulated ${HERO} price paths that collapse into a fan of 5 to 95 percent bands`}
            />
          ) : (
            <Skeleton className="h-[340px]" />
          )}
        </div>
      </section>

      <section className="grid gap-4 md:grid-cols-3">
        {[
          { href: `/stock/${HERO}`, title: "Simulate", text: "Fan chart of where the price may be at the close, a week or a month out, with P(up), VaR and ES." },
          { href: "/lab", title: "Reduce variance", text: "Race Monte Carlo estimators at equal cost and see how much less noise each method leaves." },
          { href: "/advisor", title: "Get advice", text: "Enter your shares and a buy budget; get BUY, SELL or HOLD, with what it does to your risk and costs." },
        ].map((c, i) => (
          <motion.div key={c.href} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.15 * i + 0.2 }}>
            <Link href={c.href} className="card block h-full p-5 transition-colors hover:border-accent/50">
              <h2 className="mb-2 font-semibold">{c.title} <span aria-hidden="true">→</span></h2>
              <p className="text-sm leading-relaxed text-muted">{c.text}</p>
            </Link>
          </motion.div>
        ))}
      </section>

      <section aria-labelledby="how" className="space-y-6">
        <h2 id="how" className="text-2xl font-semibold tracking-tight">How it works</h2>
        <div className="grid gap-4 md:grid-cols-3">
          <Step n={1} title="Simulate paths" art={<PathsDiagram />}>
            Today&apos;s volatility comes from models fitted to past data only (HAR-RV-IV, GJR-GARCH, and plain
            historical volatility), spread across the session by its usual intraday pattern. Prices are simulated
            from now to the horizon with zero drift: the app does not claim to know the direction.
          </Step>
          <Step n={2} title="Reduce the variance" art={<VarianceDiagram />}>
            Plain Monte Carlo error shrinks like 1/sqrt(N). Control variates, quasi-random (Sobol) points, antithetic
            pairs and common random numbers cut that error by factors of 10 to over 1,000 at the same cost, so
            forecasts and advice are fast and stable.
          </Step>
          <Step n={3} title="Advise, within your budget" art={<AdviceDiagram />}>
            An exact dynamic program solves the trade-off between trading costs and end-of-day risk. Each interval,
            simulated rollouts try every allowed trade; one is suggested only when it beats waiting and the plan for the
            day beats holding to the close. Buys can never exceed your max buy budget.
          </Step>
        </div>
        <p className="text-xs text-muted">
          Forecasts are uncertain and are not financial advice. Errors shown: simulation error (shrinks with more
          paths) and model uncertainty (disagreement between models; does not shrink). Results behind these methods
          are in results/SUMMARY.md of the repository.
        </p>
      </section>
    </div>
  );
}

function Step({ n, title, art, children }: { n: number; title: string; art: React.ReactNode; children: React.ReactNode }) {
  return (
    <motion.div className="card p-5" initial={{ opacity: 0, y: 16 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, amount: 0.2 }} transition={{ duration: 0.4, delay: 0.08 * n }}>
      <div className="mb-3">{art}</div>
      <div className="num mb-3 flex h-7 w-7 items-center justify-center rounded-full bg-accent/15 text-sm text-accent">{n}</div>
      <h3 className="mb-2 font-medium">{title}</h3>
      <p className="text-sm leading-relaxed text-muted">{children}</p>
    </motion.div>
  );
}
