import Link from "next/link";

function Sec({ id, title, children }: { id: string; title: string; children: React.ReactNode }) {
  return (
    <section id={id} className="scroll-mt-28 space-y-3 text-[15px] leading-relaxed text-text/90">
      <h2 className="text-xl font-semibold tracking-tight text-text">{title}</h2>
      {children}
    </section>
  );
}

function Formula({ children }: { children: React.ReactNode }) {
  return <p className="num overflow-x-auto whitespace-nowrap rounded-lg border border-border bg-surface p-3 text-sm text-accent">{children}</p>;
}

const TOC = [
  ["simulate", "Simulating prices"], ["volatility", "Forecasting volatility"], ["errors", "Two kinds of error"],
  ["variance", "Reducing the variance"], ["advisor", "The advisor"], ["limits", "Limitations"], ["refs", "References"],
];
const REFS = [
  "Glasserman (2003), Monte Carlo Methods in Financial Engineering",
  "Owen (1995), randomly permuted nets and sequences (scrambled Sobol points)",
  "Corsi (2009), a simple model of realized volatility (HAR)",
  "Glosten, Jagannathan and Runkle (1993), GJR-GARCH",
  "Almgren and Chriss (2001), optimal execution of portfolio transactions",
  "Bertsekas (2019), Reinforcement Learning and Optimal Control (rollout)",
  "Williams (1992), REINFORCE; Greensmith, Bartlett and Baxter (2004), variance reduction for policy gradients",
  "Abdi and Ranaldo (2017), bid-ask spreads from close, high and low prices",
  "Gneiting and Raftery (2007), proper scoring rules (CRPS)",
];

export default function Methodology() {
  return (
    <div className="grid gap-10 lg:grid-cols-[200px_minmax(0,1fr)]">
      <nav aria-label="On this page" className="hidden text-sm lg:block">
        <ul className="sticky top-28 space-y-2">
          {TOC.map(([id, t]) => <li key={id}><a className="text-muted hover:text-text" href={`#${id}`}>{t}</a></li>)}
        </ul>
      </nav>
      <article className="min-w-0 max-w-2xl space-y-10">
        <header>
          <h1 className="text-3xl font-semibold tracking-tight">How it works, and where it can be wrong</h1>
          <p className="mt-3 text-muted">
            The method in plain terms, with the key formulas. Measured results are on the{" "}
            <Link className="text-accent hover:underline" href="/accuracy">Accuracy</Link> page.
          </p>
        </header>
        <Sec id="simulate" title="Simulating prices">
          <p>
            Nobody knows where a stock will close. What can be estimated is how widely it tends to move. The app draws
            thousands of possible prices with that spread and reads the answers off the results: the share that end
            higher, the middle 90%, the average of the worst 5%.
          </p>
          <Formula>next price = price x (1 + volatility x shock), average shock = 0</Formula>
          <p>
            The average shock is zero on purpose. The app has no tested signal for direction, so it does not pretend to
            have one. That is why P(up) is always close to 50%.
          </p>
        </Sec>
        <Sec id="volatility" title="Forecasting volatility">
          <p>
            Three models estimate the size of the moves, each from past data only. HAR-RV-IV combines daily, weekly and
            monthly realized volatility with the VIX. GJR-GARCH reacts more to falls than to rises. A plain 63-day
            average is the simple benchmark.
          </p>
          <p>
            Trading is busiest near the open and the close, so the day&apos;s variance is spread over the session using
            the last 60 days. As the day goes on, the forecast adjusts to how volatile it has been so far.
          </p>
        </Sec>
        <Sec id="errors" title="Two kinds of error">
          <p>
            <strong>Simulation error</strong> comes from using a finite number of paths. It shrinks as more are drawn,
            and the app measures it by repeating the calculation with independent random numbers.
          </p>
          <p>
            <strong>Model uncertainty</strong> comes from the model being wrong. More paths do not help. The app shows
            how far its models disagree. The true error can be larger, because all of them can be wrong in the same way.
          </p>
          <p>The two are always shown apart: a tiny simulation error says nothing about whether the model is right.</p>
        </Sec>
        <Sec id="variance" title="Reducing the variance">
          <p>
            With plain Monte Carlo, ten times less error takes a hundred times more paths. Variance reduction gets there
            more cheaply: pair each draw with its mirror image, spread points evenly instead of randomly, or correct the
            estimate with a related quantity whose answer is known.
          </p>
          <p>
            The same idea helps the learning agent. The surprise part of each price change averages out to zero, so it
            can be dropped from the reward without changing which policy is best:
          </p>
          <Formula>reward = shares x expected move - trading cost - risk penalty</Formula>
          <p>Compare the methods yourself in the <Link className="text-accent hover:underline" href="/lab">VR Lab</Link>.</p>
        </Sec>
        <Sec id="advisor" title="The advisor">
          <p>
            Each interval the advisor knows the time left, the price, the shares held and the budget left. Trading costs
            money now; holding carries risk until the close. A dynamic program solves that trade-off for the whole day.
          </p>
          <p>
            At each decision it then tries every allowed trade size on the same simulated paths, followed by the plan. A
            trade is suggested only if it beats waiting one interval (the lower end of the 90% interval is above zero) and
            the plan beats holding to the close by more than $1. Otherwise the advice is HOLD. The $1 applies to the whole
            plan, because the plan often sells in several steps that are each worth little.
          </p>
          <p>
            If you choose to be flat by the close, the last suggestion of the day is the trade that gets you to your target,
            without the $1 test. Very large positions are planned in lots, so suggestions are multiples of, say, 14 shares.
          </p>
          <p>The max buy budget is a hard limit, costs included. Sales do not refill it. The app never sends an order anywhere.</p>
        </Sec>
        <Sec id="limits" title="Limitations">
          <ul className="list-disc space-y-2 pl-5">
            <li>The advice manages risk. It does not predict direction and is not a way to beat the market.</li>
            <li>With no view on direction the advisor has no reason to buy, so expect SELL and HOLD.</li>
            <li>Sudden news and price jumps are not modelled separately, so ranges can be too narrow on such days.</li>
            <li>Spread and market impact are estimates from 1-minute bars, not real quotes.</li>
            <li>The 90% interval on a suggested trade covers simulation error only.</li>
            <li>Testing covered six heavily traded US tickers. Others may behave differently.</li>
            <li>Of the forecasts tested, those made at 10:00 were the least well calibrated.</li>
          </ul>
        </Sec>
        <Sec id="refs" title="References">
          <ul className="space-y-2 text-sm text-muted">{REFS.map((r) => <li key={r}>{r}</li>)}</ul>
        </Sec>
      </article>
    </div>
  );
}
