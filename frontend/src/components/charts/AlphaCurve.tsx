"use client";

import { useWidth } from "./useWidth";

/** Validation F1 as a function of the fusion weight α, with the selected α marked. Figma: "Hybrid score fusion". */
export function AlphaCurve({ points, selected, height = 150 }: { points: Array<{ alpha: number; value: number }>; selected: number; height?: number }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const padL = 36, padB = 22, padT = 8, padR = 8;
  const innerW = width - padL - padR, innerH = height - padB - padT;
  const vals = points.map((p) => p.value);
  const lo = Math.max(0, Math.floor((Math.min(...vals, 1) - 0.02) * 50) / 50);
  const hi = Math.min(1, Math.ceil((Math.max(...vals, 0) + 0.01) * 50) / 50);
  const x = (a: number) => padL + a * innerW;
  const y = (v: number) => padT + innerH - ((v - lo) / Math.max(1e-6, hi - lo)) * innerH;
  const sorted = [...points].sort((a, b) => a.alpha - b.alpha);
  const d = sorted.map((p, i) => `${i ? "L" : "M"}${x(p.alpha).toFixed(1)} ${y(p.value).toFixed(1)}`).join(" ");
  const sel = sorted.reduce((best, p) => (Math.abs(p.alpha - selected) < Math.abs(best.alpha - selected) ? p : best), sorted[0] ?? { alpha: selected, value: lo });
  const ticks = [lo, (lo + hi) / 2, hi];
  return (
    <div ref={ref} className="chart-box">
      <svg className="chart" width={width} height={height} role="img" aria-label={`Validation F1 by alpha; selected alpha ${selected}`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={padL} x2={width - padR} y1={y(t)} y2={y(t)} stroke="var(--border-default)" />
            <text x={0} y={y(t) + 4}>{t.toFixed(2)}</text>
          </g>
        ))}
        <path d={d} fill="none" stroke="var(--model-hybrid)" strokeWidth={2} strokeLinejoin="round" />
        <line x1={x(sel.alpha)} x2={x(sel.alpha)} y1={padT} y2={padT + innerH} stroke="var(--text-primary)" />
        <circle cx={x(sel.alpha)} cy={y(sel.value)} r={5} fill="var(--model-hybrid)" stroke="var(--bg-surface)" strokeWidth={1.5} />
        {[0, 0.25, 0.5, 0.75, 1].map((a) => <text key={a} x={x(a)} y={height - 4} textAnchor={a === 0 ? "start" : a === 1 ? "end" : "middle"}>α {a}</text>)}
      </svg>
    </div>
  );
}
