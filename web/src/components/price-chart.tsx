"use client";

import { useEffect, useRef } from "react";
import type { IChartApi, IPrimitivePaneRenderer, ISeriesApi, ISeriesPrimitive, SeriesAttachedParameter, Time, UTCTimestamp } from "lightweight-charts";
import type { Bar, FanPoint } from "@/lib/api";
import { clock } from "@/lib/api";
import { fonts, sim } from "@/lib/theme";

const FAN_STYLE: Record<string, { color: string; width: 1 | 2; style: 0 | 2 }> = {
  p5: { color: "rgba(157,178,255,0.55)", width: 1, style: 2 },
  p25: { color: "rgba(157,178,255,0.9)", width: 1, style: 2 },
  p50: { color: "rgba(230,237,243,0.85)", width: 2, style: 2 },
  p75: { color: "rgba(157,178,255,0.9)", width: 1, style: 2 },
  p95: { color: "rgba(157,178,255,0.55)", width: 1, style: 2 },
};

type Pt = { time: UTCTimestamp; value: number };

/** Shades the 5-95% and 25-75% bands behind the lines (lightweight-charts has no band series of its own). */
class Bands implements ISeriesPrimitive<Time> {
  data: Record<string, Pt[]> = {};
  private at: SeriesAttachedParameter<Time> | null = null;
  attached(p: SeriesAttachedParameter<Time>) { this.at = p; }
  detached() { this.at = null; }
  set(d: Record<string, Pt[]>) { this.data = d; this.at?.requestUpdate(); }
  paneViews() {
    return [{ zOrder: () => "bottom" as const, renderer: () => ({ draw: (t: Parameters<IPrimitivePaneRenderer["draw"]>[0]) => this.draw(t) }) }];
  }
  private draw(target: Parameters<IPrimitivePaneRenderer["draw"]>[0]) {
    const a = this.at;
    if (!a) return;
    target.useMediaCoordinateSpace(({ context: ctx }) => {
      for (const [lo, hi, alpha] of [["p5", "p95", 0.12], ["p25", "p75", 0.2]] as const) {
        const xy = (p: Pt) => [a.chart.timeScale().timeToCoordinate(p.time), a.series.priceToCoordinate(p.value)] as const;
        const edge = [...(this.data[lo] ?? []).map(xy), ...[...(this.data[hi] ?? [])].reverse().map(xy)];
        if (edge.length < 4 || edge.some(([x, y]) => x === null || y === null)) continue;
        ctx.fillStyle = sim(alpha);
        ctx.beginPath();
        edge.forEach(([x, y], i) => (i ? ctx.lineTo(x!, y!) : ctx.moveTo(x!, y!)));
        ctx.closePath();
        ctx.fill();
      }
    });
  }
}

/** Today's 1-minute prices (TradingView lightweight-charts) with the Monte Carlo fan to the close. */
export function PriceChart({ bars, fan, session, minutes = 390, height = 380 }: {
  bars: Bar[];
  fan: FanPoint[] | null;
  session: string;
  minutes?: number;
  height?: number;
}) {
  const box = useRef<HTMLDivElement>(null);
  const api = useRef<{ chart: IChartApi; price: ISeriesApi<"Area">; fan: Record<string, ISeriesApi<"Line">>; bands: Bands } | null>(null);
  const base = Date.UTC(+session.slice(0, 4), +session.slice(5, 7) - 1, +session.slice(8, 10)) / 1000 + 9.5 * 3600;
  const toTime = (minute: number) => (base + minute * 60) as UTCTimestamp;
  const toMinute = (t: number) => (t - base) / 60;

  useEffect(() => {
    let disposed = false;
    import("lightweight-charts").then((lc) => {
      if (disposed || !box.current) return;
      const chart = lc.createChart(box.current, {
        height,
        autoSize: true,
        layout: { background: { color: "transparent" }, textColor: "#93a1af", fontFamily: fonts().mono, attributionLogo: true },
        grid: { vertLines: { visible: false }, horzLines: { color: "#18212b" } },
        rightPriceScale: { borderColor: "#1e2833" },
        timeScale: {
          borderColor: "#1e2833",
          timeVisible: true,
          // a label right at the edge would be cut in half
          tickMarkFormatter: (t: number) => (toMinute(t) < 8 || toMinute(t) > minutes - 8 ? "" : clock(toMinute(t))),
        },
        localization: { timeFormatter: (t: number) => clock(toMinute(t)) },
        crosshair: { mode: 0 },
        // the whole session is always shown: let the wheel and vertical swipes scroll the page instead
        handleScroll: { mouseWheel: false, pressedMouseMove: false, vertTouchDrag: false, horzTouchDrag: false },
        handleScale: { mouseWheel: false, pinch: false, axisPressedMouseMove: false },
      });
      const price = chart.addSeries(lc.AreaSeries, {
        lineColor: "#e6edf3",
        topColor: "rgba(230,237,243,0.13)",
        bottomColor: "rgba(230,237,243,0)",
        lineWidth: 2,
        priceLineVisible: true,
      });
      const fanSeries: Record<string, ISeriesApi<"Line">> = {};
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
      const bands = new Bands();
      price.attachPrimitive(bands);
      api.current = { chart, price, fan: fanSeries, bands };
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
    // the chart spaces points evenly, so give it every minute of the day: empty ones keep the time axis true
    const close = new Map(bars.map((b) => [b.minute + 1, b.close]));
    a.price.setData(Array.from({ length: minutes + 1 }, (_, m) => {
      const value = close.get(m);
      return value === undefined ? { time: toTime(m) } : { time: toTime(m), value };
    }));
    const lines: Record<string, Pt[]> = {};
    for (const k of Object.keys(FAN_STYLE)) {
      const pts = (fan ?? [])
        .map((f) => ({ m: Number(f.t.replace("minute ", "")), v: f[k as keyof FanPoint] as number }))
        .filter((p) => Number.isFinite(p.m))
        .map((p) => ({ time: toTime(p.m), value: p.v }));
      // drop duplicate times (lightweight-charts needs strictly increasing times)
      const uniq = pts.filter((p, i) => i === 0 || p.time > pts[i - 1].time);
      a.fan[k].setData(uniq);
      lines[k] = uniq;
    }
    a.bands.set(lines);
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
