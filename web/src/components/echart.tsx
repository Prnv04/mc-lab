"use client";

import { useEffect, useRef } from "react";
import type { EChartsOption } from "echarts";
import { C, fonts } from "@/lib/theme";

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
  axisLine: { lineStyle: { color: "#2c3947" } },
  axisTick: { show: false },
  splitLine: { lineStyle: { color: "#18212b" } },
};

const TOOLTIP = { trigger: "axis" as const, confine: true, backgroundColor: C.surface2, borderColor: "#2c3947", textStyle: { color: C.text, fontSize: 12 }, axisPointer: { lineStyle: { color: "#5b6b7a" } } };

function withTheme(o: EChartsOption): EChartsOption {
  const font = fonts();
  type Axis = { axisLabel?: object };
  // the label style is merged, so an axis that only sets a formatter keeps the font and colour
  const one = (x: Axis) => ({ ...AXIS, ...x, axisLabel: { color: C.muted, fontFamily: font.mono, fontSize: 11, ...x.axisLabel } });
  const ax = (a: unknown) => (Array.isArray(a) ? a.map(one) : a ? one(a as Axis) : a);
  return {
    backgroundColor: "transparent",
    textStyle: { color: "#e6edf3", fontFamily: font.sans },
    animation: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
    animationDuration: 400,
    grid: { left: 56, right: 20, top: 30, bottom: 36 },
    ...o,
    // merged, not replaced: a chart that only lists its series would otherwise lose the position (echarts puts it at the bottom, on the axis)
    legend: { type: "scroll", top: 0, textStyle: { color: "#93a1af" }, pageTextStyle: { color: "#93a1af" }, ...(o.legend as object | undefined) },
    tooltip: { ...TOOLTIP, ...(o.tooltip as object | undefined) },
    xAxis: ax(o.xAxis) as EChartsOption["xAxis"],
    yAxis: ax(o.yAxis) as EChartsOption["yAxis"],
  };
}
