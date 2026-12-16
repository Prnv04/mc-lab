"use client";

import { useEffect, useRef } from "react";
import type { Bar, FanPoint } from "@/lib/api";
import { clock } from "@/lib/api";

const FAN_STYLE: Record<string, { color: string; width: 1 | 2; style: 0 | 2 }> = {
  p5: { color: "rgba(56,189,248,0.55)", width: 1, style: 2 },
  p25: { color: "rgba(56,189,248,0.9)", width: 1, style: 2 },
  p50: { color: "rgba(230,237,243,0.85)", width: 2, style: 2 },
  p75: { color: "rgba(56,189,248,0.9)", width: 1, style: 2 },
  p95: { color: "rgba(56,189,248,0.55)", width: 1, style: 2 },
};

/** Today's 1-minute prices (TradingView lightweight-charts) with the Monte Carlo fan to the close. */
export function PriceChart({ bars, fan, session, minutes = 390, height = 380 }: {
  bars: Bar[];
  fan: FanPoint[] | null;
  session: string;
  minutes?: number;
  height?: number;
}) {
  const box = useRef<HTMLDivElement>(null);
  const api = useRef<{ chart: import("lightweight-charts").IChartApi; price: import("lightweight-charts").ISeriesApi<"Area">; fan: Record<string, import("lightweight-charts").ISeriesApi<"Line">> } | null>(null);
  const base = Date.UTC(+session.slice(0, 4), +session.slice(5, 7) - 1, +session.slice(8, 10)) / 1000 + 9.5 * 3600;
  const toTime = (minute: number) => (base + minute * 60) as import("lightweight-charts").UTCTimestamp;
  const toMinute = (t: number) => (t - base) / 60;

  useEffect(() => {
    let disposed = false;
    import("lightweight-charts").then((lc) => {
      if (disposed || !box.current) return;
      const chart = lc.createChart(box.current, {
        height,
        autoSize: true,
        layout: { background: { color: "transparent" }, textColor: "#8b98a5", fontFamily: "JetBrains Mono, monospace" },
        grid: { vertLines: { color: "#1e2833" }, horzLines: { color: "#1e2833" } },
        rightPriceScale: { borderColor: "#1e2833" },
        timeScale: {
          borderColor: "#1e2833",
          timeVisible: true,
          tickMarkFormatter: (t: number) => clock(toMinute(t)),
        },
        localization: { timeFormatter: (t: number) => clock(toMinute(t)) },
        crosshair: { mode: 0 },
        // the whole session is always shown: let the wheel and vertical swipes scroll the page instead
        handleScroll: { mouseWheel: false, pressedMouseMove: false, vertTouchDrag: false, horzTouchDrag: false },
        handleScale: { mouseWheel: false, pinch: false, axisPressedMouseMove: false },
      });
      const price = chart.addSeries(lc.AreaSeries, {
        lineColor: "#e6edf3",
        topColor: "rgba(56,189,248,0.25)",
        bottomColor: "rgba(56,189,248,0.0)",
        lineWidth: 2,
        priceLineVisible: true,
      });
      const fanSeries: Record<string, import("lightweight-charts").ISeriesApi<"Line">> = {};
      for (const [k, s] of Object.entries(FAN_STYLE)) {
        fanSeries[k] = chart.addSeries(lc.LineSeries, {
          color: s.color,
          lineWidth: s.width,
          lineStyle: s.style,
          priceLineVisible: false,
          lastValueVisible: true,
          crosshairMarkerVisible: false,
          title: k.replace("p", "") + "%",
        });
      }
      api.current = { chart, price, fan: fanSeries };
      update();
    });
    return () => {
      disposed = true;
      api.current?.chart.remove();
      api.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session]);

  useEffect(update);

  function update() {
    const a = api.current;
    if (!a) return;
    a.price.setData(bars.map((b) => ({ time: toTime(b.minute + 1), value: b.close })));
    for (const k of Object.keys(FAN_STYLE)) {
      const pts = (fan ?? [])
        .map((f) => ({ m: Number(f.t.replace("minute ", "")), v: f[k as keyof FanPoint] as number }))
        .filter((p) => Number.isFinite(p.m))
        .map((p) => ({ time: toTime(p.m), value: p.v }));
      // drop duplicate times (lightweight-charts needs strictly increasing times)
      const uniq = pts.filter((p, i) => i === 0 || p.time > pts[i - 1].time);
      a.fan[k].setData(uniq);
    }
    if (!bars.length && !fan?.length) return; // the time scale needs at least one point
    a.chart.timeScale().setVisibleRange({ from: toTime(0), to: toTime(minutes) });
  }

  return (
    <div
      ref={box}
      role="img"
      aria-label="Price chart of today's 1-minute prices with the simulated 5, 25, 50, 75 and 95 percent bands to the close"
      style={{ width: "100%", height }}
    />
  );
}
