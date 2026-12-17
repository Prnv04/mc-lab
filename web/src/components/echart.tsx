"use client";

import { useEffect, useRef } from "react";
import type { EChartsOption } from "echarts";

/** Apache ECharts in a div; ``label`` is the chart's accessible name. */
export function EChart({ option, height = 300, label }: { option: EChartsOption; height?: number; label: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const chart = useRef<import("echarts").ECharts | null>(null);

  useEffect(() => {
    let disposed = false;
    let ro: ResizeObserver | null = null;
    import("echarts").then((ec) => {
      if (disposed || !ref.current) return;
      chart.current = ec.init(ref.current, undefined, { renderer: "canvas" });
      chart.current.setOption(withTheme(option));
      ro = new ResizeObserver(() => chart.current?.resize());
      ro.observe(ref.current);
    });
    return () => {
      disposed = true;
      ro?.disconnect();
      chart.current?.dispose();
      chart.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    chart.current?.setOption(withTheme(option), { notMerge: true });
  }, [option]);

  return <div ref={ref} role="img" aria-label={label} style={{ width: "100%", height }} />;
}

const AXIS = {
  axisLine: { lineStyle: { color: "#1e2833" } },
  axisLabel: { color: "#8b98a5", fontFamily: "var(--font-jetbrains), monospace", fontSize: 11 },
  splitLine: { lineStyle: { color: "#1e2833" } },
};

const TOOLTIP = { trigger: "axis" as const, confine: true, backgroundColor: "#16202b", borderColor: "#1e2833", textStyle: { color: "#e6edf3" } };

function withTheme(o: EChartsOption): EChartsOption {
  const ax = (a: unknown) =>
    Array.isArray(a) ? a.map((x) => ({ ...AXIS, ...x })) : a ? { ...AXIS, ...(a as object) } : a;
  return {
    backgroundColor: "transparent",
    textStyle: { color: "#e6edf3", fontFamily: "var(--font-inter), sans-serif" },
    animation: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
    animationDuration: 400,
    grid: { left: 56, right: 20, top: 30, bottom: 36 },
    ...o,
    // merged, not replaced: a chart that only lists its series would otherwise lose the position (echarts puts it at the bottom, on the axis)
    legend: { type: "scroll", top: 0, textStyle: { color: "#8b98a5" }, pageTextStyle: { color: "#8b98a5" }, ...(o.legend as object | undefined) },
    tooltip: { ...TOOLTIP, ...(o.tooltip as object | undefined) },
    xAxis: ax(o.xAxis) as EChartsOption["xAxis"],
    yAxis: ax(o.yAxis) as EChartsOption["yAxis"],
  };
}
