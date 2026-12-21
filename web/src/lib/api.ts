// Client for the MonteCarlo Lab API (src/mclab/api/app.py).

/** Where the API is: NEXT_PUBLIC_API ("/api" when hosted), else port 8000 on the machine that served the page. */
function base(): string {
  return process.env.NEXT_PUBLIC_API || `http://${typeof window === "undefined" ? "127.0.0.1" : window.location.hostname}:8000`;
}

export function streamUrl(): string {
  return new URL(base() + "/stream", window.location.href).href.replace(/^http/, "ws");
}

/** Fired when the server says the login is gone, so that the sign-in page comes back. */
export const SIGNED_OUT = "mclab-signed-out";

async function call(path: string, init: RequestInit = {}): Promise<Response> {
  const r = await fetch(base() + path, { cache: "no-store", credentials: "include", ...init });
  if (!r.ok) {
    if (r.status === 401) window.dispatchEvent(new Event(SIGNED_OUT));
    throw new Error(await errorText(r));
  }
  return r;
}

const json = (method: string, body: unknown): RequestInit => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const get = async <T>(path: string): Promise<T> => (await call(path)).json();
export const post = async <T>(path: string, body: unknown): Promise<T> => (await call(path, json("POST", body))).json();
export const put = async <T>(path: string, body: unknown): Promise<T> => (await call(path, json("PUT", body))).json();
export const del = async <T>(path: string): Promise<T> => (await call(path, { method: "DELETE" })).json();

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
  const r = await call(path, json("POST", body));
  if (!r.body) throw new Error("no response body");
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
  nyse?: { open: boolean; next_open: string | null; close: string | null; now: string; half_day?: boolean };
  session_minutes: number; // 390, or 210 on a half day
  feed?: Freshness & { stream: boolean }; // live mode only
  history?: { behind: number; updating: boolean };
};

export type Freshness = { stale: boolean; age_s: number | null; reason: string | null };
export type TickerState = { ticker: string; state: "ready" | "preparing" | "available" | "unknown"; detail?: string };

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
  feed?: Freshness;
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
  label: "BUY" | "SELL" | "HOLD" | "CLOSED" | "PAUSED";
  action: number;
  shares: number;
  minute: number;
  t?: number;
  price: number;
  price_source: string;
  gain?: number;
  gain_lo?: number;
  gain_hi?: number;
  day_gain?: number;
  day_gain_lo?: number;
  day_gain_hi?: number;
  ci_level?: number;
  numerical_se?: number;
  cost?: number;
  spend?: number;
  q: number;
  q_after?: number;
  corrected?: boolean; // the user reported a different holding after this advice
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
  lot?: number;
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

export const signed = (x: number, d = 2, unit = "") => {
  const a = Math.abs(x).toFixed(d);
  return (Number(a) === 0 ? "" : x > 0 ? "+" : "-") + a + unit; // no "-0"
};

export const pct = (x: number, d = 1) => (100 * x).toFixed(d) + "%";

/** Session minute (0 = 09:30 New York) to a clock label. */
export function clock(minute: number): string {
  const m = Math.round(minute) + 9 * 60 + 30;
  const h = Math.floor(m / 60);
  const mm = String(m % 60).padStart(2, "0");
  return `${h > 12 ? h - 12 : h}:${mm} ${h >= 12 ? "pm" : "am"}`;
}

// ---------------------------------------------------------------- Phase 7b views

export type MarketRow = {
  symbol: string; name: string; sector: string; close: number; change_pct: number; dollar_volume: number;
  vol_annual: number; p_up: number; lo90: number; hi90: number; live?: boolean;
};
export type MarketView = { index: string; asof: string; live_at?: string; rows: MarketRow[]; size_by: string; model: string };
export type VixView = {
  asof: string; vix9d: number | null; vix: number; vix3m: number | null; regime: "calm" | "normal" | "stressed";
  percentile_1y: number; inverted: boolean; implied_daily_move: number; history: { date: string; vix: number }[];
};
export type OptionRow = {
  strike: number; bid: number; ask: number; mid: number; mc: number; mc_se: number; bs: number; model_error: number;
  delta: number; vega_per_pt: number; market_iv: number;
};
export type OptionsView = {
  ticker: string; snapshot: string; spot: number; spot_date: string; expiry: string; expiries: string[];
  kind: "call" | "put"; sigma: number; rate: number; n_paths: number; rows: OptionRow[]; notes: string[];
};
export type Yesterday = {
  session: string; fan: FanPoint[]; realized: { minute: number; price: number }[]; close: number;
  quantiles: Record<string, number>; inside_90: boolean; inside_50: boolean;
};
export type OutlookSide = { counts: number[]; mean: number; std: number; p5: number; p95: number; es95: number };
export type Outlook = { from_minute: number; n_paths: number; edges: number[]; follow: OutlookSide; hold: OutlookSide };
export type ForecastScore = {
  horizon: string; model: string; crps_mean: number; crps_numerical_sd: number; cov50_mean: number; cov80_mean: number;
  cov95_mean: number; pit_ks: number; dm_stat_vs_gbm: number | null; n_forecasts: number;
};
export type BacktestRow = {
  mean_pnl: number; std_pnl: number; cvar95: number; mean_cost: number; std_ratio_vs_hold: number | null;
  std_ratio_ci_lo: number | null; std_ratio_ci_hi: number | null;
};
export type Accuracy = {
  forecast_models?: ForecastScore[];
  forecast_config?: { tickers: string[]; heldout_from: string; last_day: string; n_draws: number; seeds: number[] };
  advisor_backtest?: Record<string, BacktestRow>;
  advisor_backtest_config?: { n_days: number; position_usd: number; B_max: number; tickers: string[] };
  paper_trading: { n: number; trades: number; mean_trade_gain: number | null; total_gain: number | null; mean_expected_gain: number | null };
  data_freshness: Record<string, string>;
};

export type Holding = {
  ticker: string; shares: number; budget_usd: number; interval_min: number;
  eod_mode: "hold" | "flat"; flat_target: "zero" | "initial"; risk: "low" | "medium" | "high";
};
