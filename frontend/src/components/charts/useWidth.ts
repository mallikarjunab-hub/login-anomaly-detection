"use client";

import { useEffect, useRef, useState } from "react";

/** Measure the container so SVG charts draw at true pixel size (crisp text, no scaling). */
export function useWidth<T extends HTMLElement>(initial = 600) {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(initial);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(120, Math.floor(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width] as const;
}

export function niceMax(v: number): number {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const n = v / p;
  const step = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 10;
  return step * p;
}

export function fmtTick(v: number): string {
  if (v >= 1000) return `${Number((v / 1000).toFixed(2))}k`;
  return Number.isInteger(v) ? String(v) : v.toFixed(2);
}
