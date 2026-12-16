"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { clock, post } from "@/lib/api";
import { useAccount } from "./account";
import { useMarket } from "./market-context";

const LINKS = [
  { href: "/", label: "Home" },
  { href: "/market", label: "Market" },
  { href: "/stock/SPY", label: "Stock" },
  { href: "/lab", label: "VR Lab" },
  { href: "/advisor", label: "Advisor" },
  { href: "/accuracy", label: "Accuracy" },
  { href: "/methodology", label: "Methodology" },
  { href: "/settings", label: "Settings" },
];

export function Nav() {
  const path = usePathname();
  const { required, user, signOut } = useAccount();
  const { status, apiDown, refreshStatus } = useMarket();
  const menu = useRef<HTMLElement>(null);
  // on narrow screens the menu scrolls sideways: bring the current page's link into view
  useEffect(() => {
    const el = menu.current?.querySelector<HTMLElement>('[aria-current="page"]');
    if (el && menu.current) menu.current.scrollLeft = el.offsetLeft - menu.current.offsetLeft - 60;
  }, [path]);
  return (
    <header className="sticky top-0 z-30 border-b border-border bg-bg/80 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3 md:px-6">
        <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight">
          <span aria-hidden="true" className="inline-block h-2.5 w-2.5 rounded-full bg-accent shadow-[0_0_12px_#38bdf8]" />
          MonteCarlo Lab
        </Link>
        <nav ref={menu} aria-label="Main" className="no-scrollbar order-last -mx-1 flex w-full gap-1 overflow-x-auto text-sm lg:order-none lg:mx-0 lg:w-auto">
          {LINKS.map((l) => {
            const active = l.href === "/" ? path === "/" : path.startsWith(l.href.split("/").slice(0, 2).join("/"));
            return (
              <Link
                key={l.href}
                href={l.href}
                aria-current={active ? "page" : undefined}
                className={`shrink-0 rounded-md px-2.5 py-1.5 transition-colors ${active ? "bg-surface-2 text-text" : "text-muted hover:text-text"}`}
              >
                {l.label}
              </Link>
            );
          })}
        </nav>
        <div className="ml-auto flex flex-wrap items-center justify-end gap-2 text-xs">
          {apiDown ? (
            <span className="rounded-md border border-down/50 bg-down/10 px-2 py-1 text-down-soft">
              API not reachable: start it with <code className="num">python -m mclab.api</code>
            </span>
          ) : status?.replay ? (
            user?.admin && replayControls()
          ) : status ? (
            liveBadge()
          ) : null}
          {required && user && (
            <span className="flex items-center gap-2 text-muted">
              {user.name}
              <button className="rounded-md bg-surface-2 px-2 py-1 text-text hover:bg-border" onClick={signOut}>Sign out</button>
            </span>
          )}
        </div>
      </div>
      {status?.replay && !apiDown && (
        <div className="border-t border-gold/30 bg-gold/10 py-1 text-center text-xs font-medium tracking-wide text-gold">
          {status.replay.label} - replayed 1-minute bars, {clock(status.minute)} New York ({status.replay.speed}x
          {status.replay.paused ? ", paused" : ""})
        </div>
      )}
      {!apiDown && status?.mode === "live" && liveNotices()}
    </header>
  );
  // Plain render helpers, not components: a component declared inside Nav would be a new type on every
  // render, so React would remount it each tick (losing keyboard focus on the replay buttons).
  function liveNotices() {
    const notes = [];
    if (status?.feed?.stale) notes.push(`${status.feed.reason} Prices on screen may be old, and advice is paused.`);
    if (status?.history?.updating) notes.push(status.history.behind >= 999 ? "First start: downloading the price history. Forecasts appear when it is ready." : "Updating the price history. Forecasts use the older history until this finishes.");
    else if (status?.history?.behind) notes.push(`The price history is ${status.history.behind >= 999 ? "missing" : `${status.history.behind} session${status.history.behind > 1 ? "s" : ""} behind`}, so forecasts and day changes may be off.`);
    if (status?.nyse?.open && status.nyse.half_day) notes.push("Half day: the market closes at 1:00 pm New York.");
    return notes.map((n) => (
      <div key={n} role="status" className="border-t border-gold/30 bg-gold/10 px-4 py-1 text-center text-xs font-medium text-gold">{n}</div>
    ));
  }
  function liveBadge() {
    const open = status?.nyse?.open;
    const next = status?.nyse?.next_open ? new Date(status.nyse.next_open) : null;
    const mins = next ? Math.max(0, Math.round((next.getTime() - Date.now()) / 60000)) : null;
    return open ? (
      <span className={`num rounded-md px-2 py-1 ${status?.feed?.stale ? "bg-gold/15 text-gold" : "bg-up/15 text-up-soft"}`}>
        {status?.feed?.stale ? "DELAYED" : "LIVE"} - IEX {status?.feed?.stream ? "real time" : "every 30 s"} - {clock(status!.minute)}
      </span>
    ) : (
      <span className="rounded-md bg-surface-2 px-2 py-1 text-muted">
        Market closed, showing the last session.
        {mins != null && ` Next open in ${Math.floor(mins / 60)}h ${mins % 60}m`}
      </span>
    );
  }
  function replayControls() {
    return <ReplayBar onChange={refreshStatus} paused={!!status?.replay?.paused} speed={status?.replay?.speed ?? 1} />;
  }
}

function ReplayBar({ onChange, paused, speed }: { onChange: () => void; paused: boolean; speed: number }) {
  const [busy, setBusy] = useState(false);
  const act = (body: object) => {
    setBusy(true);
    post("/replay", body)
      .then(onChange)
      .finally(() => setBusy(false));
  };
  return (
    <div className="flex items-center gap-1" role="group" aria-label="Replay controls">
      <button
        className="rounded-md bg-surface-2 px-2 py-1 hover:bg-border disabled:opacity-50"
        disabled={busy}
        onClick={() => act({ action: paused ? "resume" : "pause" })}
      >
        {paused ? "Play" : "Pause"}
      </button>
      {[1, 10, 30, 60].map((s) => (
        <button
          key={s}
          aria-pressed={speed === s}
          className={`num rounded-md px-2 py-1 ${speed === s ? "bg-gold/20 text-gold" : "bg-surface-2 hover:bg-border"}`}
          disabled={busy}
          onClick={() => act({ speed: s })}
        >
          {s}x
        </button>
      ))}
      <button className="rounded-md bg-surface-2 px-2 py-1 hover:bg-border" disabled={busy} onClick={() => act({ minute: 0 })}>
        Restart
      </button>
    </div>
  );
}
