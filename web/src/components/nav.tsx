"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { clock, post, Status } from "@/lib/api";
import { useAccount } from "./account";
import { useMarket } from "./market-context";
import { Mark } from "./ui";

const LINKS = [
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
    <header className="sticky top-0 z-30 border-b border-border bg-bg/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1360px] flex-wrap items-center gap-x-8 gap-y-1 px-4 pt-3 md:px-8 lg:pt-0">
        <Link href="/" className="display flex items-center gap-2.5 text-[17px]">
          <Mark />
          MonteCarlo Lab
        </Link>
        <nav ref={menu} aria-label="Main" className="no-scrollbar order-last flex w-full gap-5 overflow-x-auto text-sm lg:order-none lg:w-auto">
          {LINKS.map((l) => {
            const active = path.startsWith(l.href.split("/").slice(0, 2).join("/"));
            return (
              <Link
                key={l.href}
                href={l.href}
                aria-current={active ? "page" : undefined}
                className={`shrink-0 border-b-2 py-2.5 transition-colors lg:py-4 ${active ? "border-accent text-text" : "border-transparent text-muted hover:text-text"}`}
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
          ) : status && !status.replay ? (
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
        <ReplayBar status={status} replay={status.replay} canControl={!!user?.admin} onChange={refreshStatus} />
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
}

/** The replayed day as a timeline: play, pause, change speed, or drag to any minute. */
function ReplayBar({ status, replay, canControl, onChange }: { status: Status; replay: NonNullable<Status["replay"]>; canControl: boolean; onChange: () => void }) {
  const [busy, setBusy] = useState(false);
  const [drag, setDrag] = useState<number | null>(null); // minute under the thumb while dragging
  const act = (body: object) => {
    setBusy(true);
    post("/replay", body)
      .then(onChange)
      .catch(() => undefined)
      .finally(() => { setBusy(false); setDrag(null); });
  };
  const commit = () => { if (drag !== null) act({ minute: drag }); };
  const at = drag ?? Math.min(Math.floor(status.minute), status.session_minutes);
  const day = replay.label.replace(/^REPLAY:\s*/, "");
  return (
    <div className="border-t border-gold/25 bg-gold/[0.07] text-xs">
      <div className="mx-auto flex max-w-[1360px] flex-wrap items-center gap-x-4 gap-y-1 px-4 py-1.5 md:px-8" role="group" aria-label="Replay controls">
        <span className="font-medium text-gold">Replay of {day}</span>
        <span className="num text-text">{clock(at)} <span className="text-muted">New York{replay.paused ? ", paused" : ""}</span></span>
        {canControl && (
          <>
            <input type="range" className="scrub order-last w-full md:order-none md:w-auto md:min-w-40 md:flex-1" min={0} max={status.session_minutes} step={1} value={at}
              style={{ "--done": `${(100 * at) / status.session_minutes}%` } as React.CSSProperties}
              aria-label="Time of day" aria-valuetext={clock(at)} title="Going back in time ends running advisor sessions"
              onChange={(e) => setDrag(+e.target.value)} onPointerUp={commit} onKeyUp={commit} onBlur={commit} />
            <div className="ml-auto flex items-center gap-1 md:ml-0">
              <button className="btn px-2.5 py-1" disabled={busy} onClick={() => act({ action: replay.paused ? "resume" : "pause" })}>{replay.paused ? "Play" : "Pause"}</button>
              {[1, 10, 30, 60].map((s) => (
                <button key={s} aria-pressed={replay.speed === s} disabled={busy} onClick={() => act({ speed: s })}
                  className={`num rounded-md px-1.5 py-1 ${replay.speed === s ? "bg-gold/20 text-gold" : "text-muted hover:text-text"}`}>{s}x</button>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
