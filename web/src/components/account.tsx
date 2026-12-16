"use client";

import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { get, post, SIGNED_OUT } from "@/lib/api";
import { ErrorNote } from "./ui";

export type User = { name: string; admin: boolean };
type Ctx = { required: boolean; user: User | null; signOut: () => void };

const AccountCtx = createContext<Ctx>({ required: false, user: null, signOut: () => undefined });
export const useAccount = () => useContext(AccountCtx);

/** Shows the sign-in page when the server requires accounts; otherwise the app as it is. */
export function AccountGate({ children }: { children: React.ReactNode }) {
  const [st, setSt] = useState<{ required: boolean; user: User | null } | "unknown" | "offline">("unknown");

  const check = useCallback(() => {
    get<{ required: boolean; user: User | null }>("/auth/status").then(setSt).catch(() => setSt((s) => (s === "unknown" ? "offline" : s)));
  }, []);
  useEffect(() => {
    check();
    window.addEventListener(SIGNED_OUT, check);
    return () => window.removeEventListener(SIGNED_OUT, check);
  }, [check]);
  // the page may load before the server is up: keep asking until it answers
  useEffect(() => {
    if (st !== "offline") return;
    const id = setInterval(check, 5000);
    return () => clearInterval(id);
  }, [st, check]);

  if (st === "unknown") return null;
  if (st !== "offline" && st.required && !st.user) return <SignIn onDone={(user) => setSt({ required: true, user })} />;
  const value: Ctx = {
    required: st !== "offline" && st.required,
    user: st === "offline" ? null : st.user,
    signOut: () => { post("/auth/logout", {}).finally(() => setSt({ required: true, user: null })); },
  };
  return <AccountCtx.Provider value={value}>{children}</AccountCtx.Provider>;
}

function SignIn({ onDone }: { onDone: (u: User) => void }) {
  const [joining, setJoining] = useState(false);
  const [code, setCode] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setErr(null);
    try {
      onDone(await post<User>(joining ? "/auth/signup" : "/auth/login", joining ? { code, name, password } : { name, password }));
    } catch (x) {
      setErr(String((x as Error).message ?? x));
      setBusy(false);
    }
  };
  const cls = "num w-full rounded-md border border-border bg-surface-2 px-3 py-2";

  return (
    <main className="mx-auto flex min-h-screen max-w-sm flex-col justify-center px-4 py-10">
      <h1 className="flex items-center gap-2 text-xl font-semibold">
        <span aria-hidden="true" className="inline-block h-2.5 w-2.5 rounded-full bg-accent" /> MonteCarlo Lab
      </h1>
      <p className="mt-1 text-sm text-muted">{joining ? "Create an account with your invite code." : "Sign in to continue."}</p>
      <form onSubmit={submit} className="card mt-5 space-y-4 p-5 text-sm">
        {joining && (
          <label className="block"><span className="mb-1 block text-xs text-muted">Invite code</span>
            <input className={cls} value={code} onChange={(e) => setCode(e.target.value)} required autoComplete="off" placeholder="xxxx-xxxx-xxxx-xxxx" />
          </label>
        )}
        <label className="block"><span className="mb-1 block text-xs text-muted">Username</span>
          <input className={cls} value={name} onChange={(e) => setName(e.target.value)} required autoComplete="username" autoCapitalize="none" spellCheck={false} />
        </label>
        <label className="block"><span className="mb-1 block text-xs text-muted">Password{joining && " (at least 10 characters)"}</span>
          <input className={cls} type="password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={joining ? 10 : undefined} autoComplete={joining ? "new-password" : "current-password"} />
        </label>
        {err && <div role="alert"><ErrorNote text={err} /></div>}
        <button disabled={busy} className="w-full rounded-md bg-accent px-4 py-2 font-medium text-bg disabled:opacity-50">
          {busy ? "One moment..." : joining ? "Create account" : "Sign in"}
        </button>
      </form>
      <button className="mt-4 text-sm text-accent hover:underline" onClick={() => { setJoining((j) => !j); setErr(null); }}>
        {joining ? "I already have an account" : "I have an invite code"}
      </button>
      <p className="mt-8 text-xs text-muted">Model-based forecasts and suggestions, not financial advice. The app never places orders.</p>
    </main>
  );
}
