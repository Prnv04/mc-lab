import type { FanPoint } from "./api";

const Z95 = 1.6448536269514722;

/** Per-step log variances implied by a fan's 5%-95% band (zero drift): used to draw illustrative paths. */
export function stepVariances(fan: FanPoint[]): number[] {
  if (!fan.length) return [];
  const S = fan[0].p50;
  const cum = fan.map((f) => {
    const s = (Math.log(f.p95 / S) - Math.log(f.p5 / S)) / (2 * Z95);
    return s * s;
  });
  const out: number[] = [];
  for (let i = 1; i < cum.length; i++) out.push(Math.max(cum[i] - cum[i - 1], 1e-12));
  return out;
}
