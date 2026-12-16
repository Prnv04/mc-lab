// Advisor defaults, kept on the server for each user.
import { get, put } from "./api";

export type Prefs = { budget_usd: number; interval_min: number; risk: "low" | "medium" | "high" };
export const DEFAULT_PREFS: Prefs = { budget_usd: 10000, interval_min: 5, risk: "medium" };
export const loadPrefs = () => get<Prefs>("/me/prefs");
export const savePrefs = (p: Prefs) => put<Prefs>("/me/prefs", p);
