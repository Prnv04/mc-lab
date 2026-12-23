/** Chart colours, matching globals.css. White: what happened. Violet-blue: what the model simulates.
 * Green and red: direction only. Gold: warnings, replay, and market-implied numbers. */
export const C = {
  bg: "#0a0e13", surface: "#111821", surface2: "#17212c", border: "#1e2833", text: "#e6edf3", muted: "#93a1af",
  sim: "#9db2ff", up: "#4ade80", down: "#f87171", gold: "#fbbf24",
};
export const sim = (a: number) => `rgba(157,178,255,${a})`;

/** Canvas text cannot read CSS variables, so look the loaded font families up once. */
export function fonts(): { sans: string; mono: string } {
  const s = getComputedStyle(document.documentElement);
  return { sans: s.getPropertyValue("--font-archivo") || "sans-serif", mono: s.getPropertyValue("--font-jetbrains") || "monospace" };
}
