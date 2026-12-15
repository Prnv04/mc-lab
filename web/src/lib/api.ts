// Client for the MonteCarlo Lab API (src/mclab/api/app.py).

export const API = process.env.NEXT_PUBLIC_API ?? "http://127.0.0.1:8000";
export const WS = API.replace(/^http/, "ws") + "/stream";

export async function get<T>(path: string): Promise<T> {
  const r = await fetch(API + path, { cache: "no-store" });
  if (!r.ok) throw new Error(await errorText(r));
  return r.json() as Promise<T>;
}

export async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(API + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(await errorText(r));
  return r.json() as Promise<T>;
}

async function errorText(r: Response): Promise<string> {
  try {
    const j = await r.json();
    if (typeof j.detail === "string") return j.detail;
    if (Array.isArray(j.detail)) return j.detail.map((d: { msg: string }) => d.msg).join("; ");
  } catch {
    /* not JSON */
  }
  return `HTTP ${r.status}`;
}

/** Streams newline-delimited JSON, calling onRow for each line. */
export async function postStream<T>(path: string, body: unknown, onRow: (row: T) => void): Promise<void> {
  const r = await fetch(API + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok || !r.body) throw new Error(await errorText(r));
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i: number;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (line) onRow(JSON.parse(line) as T);
    }
  }
}

// ---------------------------------------------------------------- types

export type Status = {
  mode: "replay" | "live";
  session: string;
  minute: number;
  data_delay: string;
  replay?: { speed: number; paused: boolean; label: string };
  nyse?: { open: boolean; next_open: string | null; close: string | null; now: string };
};

export type Quote = {
  ticker: string;
  price: number;
  source: string;
  mode: string;
  session: string;
  minute: number;
  open: number | null;
  prev_close: number;
  change: number;
  change_pct: number;
  half_spread_bp_est: number;
};

export type Bar = { minute: number; open: number; high: number; low: number; close: number; volume: number };

export type FanPoint = { t: string; p5: number; p25: number; p50: number; p75: number; p95: number };

export type Forecast = {
  ticker: string;
  mode: string;
  session: string;
  minute: number;
  price: number;
  price_source: string;
  horizon: "eod" | "1d" | "1w" | "1m";
  model: string;
  stats: Record<string, number>;
  price_quantiles: Record<string, number>;
  p_up: number;
  var95_usd_per_share: number;
  es95_usd_per_share: number;
  numerical_se: Record<string, number>;
  model_spread: Record<string, number>;
  error_badge: { simulation_error_usd: number; model_uncertainty_usd: number; on: string };
  weights: Record<string, number>;
  n_draws: number;
  notes: string[];
  fan: FanPoint[];
  histogram: { edges: number[]; counts: number[] };
  member_variance: Record<string, number>;
};

export type Candidate = { u: number; gain: number; lo: number; hi: number; se: number };

export type Recommendation = {
  session_id: string;
  label: "BUY" | "SELL" | "HOLD" | "CLOSED";
  action: number;
  shares: number;
  minute: number;
  t?: number;
  price: number;
  price_source: string;
  gain?: number;
  gain_lo?: number;
  gain_hi?: number;
  ci_level?: number;
  numerical_se?: number;
  cost?: number;
  spend?: number;
  q: number;
  q_after?: number;
  budget_left: number;
  budget_left_after?: number;
  budget_max: number;
  reason: string;
  next_update_in_min?: number;
  candidates?: Candidate[];
  inputs?: Record<string, string | number>;
  compute_seconds?: number;
  disclaimer?: string;
};

export type AdvisorSummary = {
  session_id: string;
  settings: Record<string, string | number | boolean | null>;
  mode: string;
  session: string;
  q: number;
  budget_left: number;
  budget_max: number;
  half_spread_bp: number;
  cap: number;
  history: Recommendation[];
};

export type LabRow = {
  problem: string;
  exact: number | null;
  replication: number;
  n_rep: number;
  n_paths: number;
  methods: {
    method: string;
    mean: number;
    stderr: number | null;
    seconds: number;
    var_ratio: number | null;
    gain: number | null;
    last: number;
  }[];
};

// ---------------------------------------------------------------- formatting

export const usd = (x: number | null | undefined, d = 2) =>
  x == null || !isFinite(x) ? "-" : "$" + x.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

export const signed = (x: number, d = 2, unit = "") =>
  (x > 0 ? "+" : x < 0 ? "-" : "") + Math.abs(x).toFixed(d) + unit;

export const pct = (x: number, d = 1) => (100 * x).toFixed(d) + "%";

/** Session minute (0 = 09:30 New York) to a clock label. */
export function clock(minute: number): string {
  const m = Math.round(minute) + 9 * 60 + 30;
  const h = Math.floor(m / 60);
  const mm = String(m % 60).padStart(2, "0");
  return `${h > 12 ? h - 12 : h}:${mm} ${h >= 12 ? "pm" : "am"}`;
}
