// Advisor defaults, kept in this browser only.
export type Prefs = { budget_usd: number; interval_min: number; risk: "low" | "medium" | "high" };

export const DEFAULT_PREFS: Prefs = { budget_usd: 10000, interval_min: 5, risk: "medium" };
const KEY = "mclab-prefs";

export function loadPrefs(): Prefs {
  try {
    const p = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    return {
      budget_usd: Number.isFinite(p.budget_usd) && p.budget_usd >= 0 ? p.budget_usd : DEFAULT_PREFS.budget_usd,
      interval_min: [1, 2, 3, 4, 5].includes(p.interval_min) ? p.interval_min : DEFAULT_PREFS.interval_min,
      risk: ["low", "medium", "high"].includes(p.risk) ? p.risk : DEFAULT_PREFS.risk,
    };
  } catch {
    return DEFAULT_PREFS;
  }
}

export function savePrefs(p: Prefs): void {
  localStorage.setItem(KEY, JSON.stringify(p));
}
