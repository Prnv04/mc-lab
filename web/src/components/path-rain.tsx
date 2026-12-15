"use client";

import { useEffect, useRef } from "react";

/** Seeded normal draws (mulberry32 + Box-Muller), so the same paths come back on every render. */
function normals(seed: number) {
  let a = seed >>> 0;
  const u = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u());
}

/**
 * Animated Monte Carlo paths ("path rain"): ``n`` zero-drift log-normal paths from ``S0`` with per-step
 * variances ``stepVar`` stream in, then collapse into the 5/25/50/75/95% fan.
 * Illustration only: the forecast numbers on the page come from the API, not from these paths.
 */
export function PathRain({ S0, stepVar, n = 300, height = 320, seed = 7, collapse = true, label, runKey = 0 }: {
  S0: number;
  stepVar: number[];
  n?: number;
  height?: number;
  seed?: number;
  collapse?: boolean;
  label: string;
  runKey?: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  // Callers often pass a fresh array on each render (live ticks re-render the page); key the effect on the values
  // so the animation does not restart from frame 0 every tick.
  const varKey = stepVar.map((v) => v.toPrecision(6)).join(",");

  useEffect(() => {
    const cv = ref.current;
    if (!cv || !stepVar.length || !(S0 > 0)) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth;
    const H = height;
    cv.width = W * dpr;
    cv.height = H * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.scale(dpr, dpr);

    const steps = stepVar.length;
    const z = normals(seed + runKey * 101);
    const paths: Float64Array[] = [];
    for (let i = 0; i < n; i++) {
      const p = new Float64Array(steps + 1);
      p[0] = S0;
      for (let t = 0; t < steps; t++) {
        const s = Math.sqrt(stepVar[t]);
        p[t + 1] = p[t] * Math.exp(s * z() - 0.5 * stepVar[t]);
      }
      paths.push(p);
    }
    const all = paths.map((p) => p[steps]).sort((a, b) => a - b);
    const lo = Math.min(S0, all[Math.floor(0.005 * n)]);
    const hi = Math.max(S0, all[Math.floor(0.995 * n)]);
    const pad = (hi - lo) * 0.08 + 1e-9;
    const y = (v: number) => H - 18 - ((v - (lo - pad)) / (hi - lo + 2 * pad)) * (H - 36);
    const x = (t: number) => 8 + (t / steps) * (W - 70);

    const q = (t: number, lv: number) => {
      const col = paths.map((p) => p[t]).sort((a, b) => a - b);
      return col[Math.min(n - 1, Math.floor(lv * n))];
    };
    const bands = [0.05, 0.25, 0.5, 0.75, 0.95].map((lv) => Array.from({ length: steps + 1 }, (_, t) => q(t, lv)));

    // Time-based (about 60 frames per second of wall time), so throttled tabs still finish on time.
    const start = performance.now();
    let frame = 0;
    const drawFrames = reduce ? 1 : 90;
    const collapseFrames = reduce ? 1 : 50;
    const total = drawFrames + (collapse ? collapseFrames : 0);
    let raf = 0;

    const draw = () => {
      ctx.clearRect(0, 0, W, H);
      const shown = Math.min(1, (frame + 1) / drawFrames);
      const fade = collapse ? Math.max(0, (frame - drawFrames) / collapseFrames) : 0;
      const tMax = Math.ceil(shown * steps);
      // paths
      ctx.lineWidth = 1;
      for (let i = 0; i < n; i++) {
        const up = paths[i][tMax] >= S0;
        ctx.strokeStyle = up ? `rgba(74,222,128,${0.16 * (1 - fade)})` : `rgba(248,113,113,${0.16 * (1 - fade)})`;
        ctx.beginPath();
        ctx.moveTo(x(0), y(S0));
        for (let t = 1; t <= tMax; t++) ctx.lineTo(x(t), y(paths[i][t]));
        ctx.stroke();
      }
      // fan
      if (fade > 0) {
        const area = (a: number[], b: number[], color: string) => {
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.moveTo(x(0), y(a[0]));
          for (let t = 1; t <= steps; t++) ctx.lineTo(x(t), y(a[t]));
          for (let t = steps; t >= 0; t--) ctx.lineTo(x(t), y(b[t]));
          ctx.closePath();
          ctx.fill();
        };
        area(bands[0], bands[4], `rgba(56,189,248,${0.14 * fade})`);
        area(bands[1], bands[3], `rgba(56,189,248,${0.24 * fade})`);
        ctx.strokeStyle = `rgba(230,237,243,${0.8 * fade})`;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x(0), y(bands[2][0]));
        for (let t = 1; t <= steps; t++) ctx.lineTo(x(t), y(bands[2][t]));
        ctx.stroke();
        ctx.font = "11px var(--font-jetbrains), monospace";
        ctx.fillStyle = `rgba(139,152,165,${fade})`;
        ["5%", "25%", "50%", "75%", "95%"].forEach((l, k) => ctx.fillText(`${l} ${bands[k][steps].toFixed(2)}`, W - 60, y(bands[k][steps]) + 4));
      }
      // current price
      ctx.fillStyle = "#e6edf3";
      ctx.beginPath();
      ctx.arc(x(0), y(S0), 3.5, 0, 2 * Math.PI);
      ctx.fill();
      if (frame >= total - 1) return; // the last frame (full fan) has been drawn
      frame = reduce ? frame + 1 : Math.min(total - 1, Math.floor((performance.now() - start) / (1000 / 60)));
      raf = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [S0, varKey, n, height, seed, collapse, runKey]);

  return <canvas ref={ref} role="img" aria-label={label} style={{ width: "100%", height }} />;
}
