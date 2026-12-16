"use client";

import { useEffect, useState } from "react";
import { get, post } from "@/lib/api";
import { DEFAULT_PREFS, loadPrefs, Prefs, savePrefs } from "@/lib/prefs";
import { useAccount } from "@/components/account";
import { useMarket } from "@/components/market-context";
import { Card, ErrorNote, Skeleton } from "@/components/ui";

type ServerStatus = { mode: string; keys: { alpaca_market_data: boolean } };

export default function SettingsPage() {
  const { apiDown } = useMarket();
  const [p, setP] = useState<Prefs>(DEFAULT_PREFS);
  const [saved, setSaved] = useState(false);
  const [st, setSt] = useState<ServerStatus | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const { required, user } = useAccount();

  useEffect(() => {
    if (apiDown) return;
    loadPrefs().then(setP).catch(() => undefined);
    get<ServerStatus>("/settings/status").then((x) => { setSt(x); setErr(null); }).catch((e) => setErr(e.message));
  }, [apiDown]);

  const set = (x: Partial<Prefs>) => { setP((o) => ({ ...o, ...x })); setSaved(false); };
  const cls = "w-full rounded-md border border-border bg-surface-2 px-2 py-1.5";

  return (
    <div className="max-w-3xl space-y-5">
      <h1 className="text-2xl font-semibold tracking-tight">Settings</h1>
      {err && <ErrorNote text={err} />}
      <Card title="Advisor defaults">
        <form className="grid gap-4 text-sm sm:grid-cols-3" onSubmit={(e) => { e.preventDefault(); savePrefs(p).then(() => { setSaved(true); setErr(null); }).catch((x) => setErr(x.message)); }}>
          <label>
            <span className="mb-1 block text-xs text-muted">Max buy budget (USD)</span>
            <input className={`num ${cls}`} type="number" min={0} step={100} required value={p.budget_usd} onChange={(e) => set({ budget_usd: Math.max(0, +e.target.value) })} />
          </label>
          <label>
            <span className="mb-1 block text-xs text-muted">Risk aversion</span>
            <select className={cls} value={p.risk} onChange={(e) => set({ risk: e.target.value as Prefs["risk"] })}>
              <option value="low">Low</option>
              <option value="medium">Medium</option>
              <option value="high">High</option>
            </select>
          </label>
          <label>
            <span className="mb-1 block text-xs text-muted">Decision interval</span>
            <select className={cls} value={p.interval_min} onChange={(e) => set({ interval_min: +e.target.value })}>
              {[1, 2, 3, 4, 5].map((m) => <option key={m} value={m}>{m} min</option>)}
            </select>
          </label>
          <div className="flex items-center gap-3 sm:col-span-3">
            <button className="rounded-md bg-accent px-4 py-2 font-medium text-bg">Save defaults</button>
            <span role="status" className="text-sm text-up-soft">{saved ? "Saved" : ""}</span>
          </div>
        </form>
        <p className="mt-3 text-xs text-muted">New advisor sessions start from these values.</p>
      </Card>
      <Card title="Connections">
        {st ? (
          <dl className="grid grid-cols-2 gap-y-3 text-sm">
            <dt className="text-muted">Data mode</dt><dd>{st.mode === "replay" ? "Replay of stored days" : "Live (IEX)"}</dd>
            <dt className="text-muted">Alpaca market-data keys</dt><dd>{st.keys.alpaca_market_data ? "Set on the server" : "Not set (needed for live mode only)"}</dd>
            <dt className="text-muted">Trading</dt><dd>Not connected, by design</dd>
          </dl>
        ) : <Skeleton className="h-20" />}
        <p className="mt-3 text-xs text-muted">Keys live in the server&apos;s .env file. They are never sent to this page.</p>
      </Card>
      {required && <PasswordCard />}
      {required && user?.admin && <PeopleCard me={user.name} />}
    </div>
  );
}

function PasswordCard() {
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    setMsg(null);
    post("/auth/password", { current, new: next })
      .then(() => { setMsg("Changed. Other devices were signed out."); setErr(null); setCurrent(""); setNext(""); })
      .catch((x) => setErr(x.message));
  };
  const cls = "w-full rounded-md border border-border bg-surface-2 px-2 py-1.5";
  return (
    <Card title="Password">
      <form onSubmit={submit} className="grid gap-4 text-sm sm:grid-cols-2">
        <label><span className="mb-1 block text-xs text-muted">Current password</span>
          <input className={cls} type="password" required autoComplete="current-password" value={current} onChange={(e) => setCurrent(e.target.value)} /></label>
        <label><span className="mb-1 block text-xs text-muted">New password (at least 10 characters)</span>
          <input className={cls} type="password" required minLength={10} autoComplete="new-password" value={next} onChange={(e) => setNext(e.target.value)} /></label>
        <div className="flex items-center gap-3 sm:col-span-2">
          <button className="rounded-md bg-surface-2 px-4 py-2 hover:bg-border">Change password</button>
          <span role="status" className="text-up-soft">{msg}</span>
        </div>
      </form>
      {err && <div className="mt-3"><ErrorNote text={err} /></div>}
    </Card>
  );
}

type Person = { id: number; name: string; admin: number; disabled: number };

function PeopleCard({ me }: { me: string }) {
  const [people, setPeople] = useState<Person[]>([]);
  const [code, setCode] = useState<{ code: string; days: number } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const load = () => get<Person[]>("/admin/users").then(setPeople).catch((x) => setErr(x.message));
  useEffect(() => { load(); }, []);
  return (
    <Card title="People">
      <ul className="divide-y divide-border/50 text-sm">
        {people.map((u) => (
          <li key={u.id} className="flex items-center gap-3 py-2">
            <span>{u.name}</span>
            <span className="text-xs text-muted">{u.admin ? "admin" : ""}{u.disabled ? " blocked" : ""}</span>
            {u.name !== me && (
              <button className="ml-auto rounded-md bg-surface-2 px-2 py-1 text-xs hover:bg-border"
                onClick={() => post(`/admin/users/${u.id}/${u.disabled ? "enable" : "disable"}`, {}).then(load).catch((x) => setErr(x.message))}>
                {u.disabled ? "Allow again" : "Block"}
              </button>
            )}
          </li>
        ))}
      </ul>
      <button className="mt-3 rounded-md bg-surface-2 px-4 py-2 text-sm hover:bg-border"
        onClick={() => post<{ code: string; days: number }>("/admin/invites", {}).then(setCode).catch((x) => setErr(x.message))}>
        Create an invite code
      </button>
      {code && <p className="mt-3 text-sm" role="status"><span className="num rounded bg-surface-2 px-2 py-1">{code.code}</span> <span className="text-muted">Works once, for {code.days} days. It is not shown again.</span></p>}
      {err && <div className="mt-3"><ErrorNote text={err} /></div>}
    </Card>
  );
}
