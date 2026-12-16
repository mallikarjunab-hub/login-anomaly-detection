"use client";

import { useState } from "react";
import { useWidth } from "./useWidth";

export interface Series { key: string; label: string; color: string; values: number[] }

/** Metric groups × model bars on a 0–1 scale. Figma: "Precision · Recall · F1". */
export function GroupedBars({ groups, series, height = 210 }: { groups: string[]; series: Series[]; height?: number }) {
  const [ref, width] = useWidth<HTMLDivElement>(312);
  const [hover, setHover] = useState<{ g: number; s: number } | null>(null);
  const padL = 28, padB = 24, padT = 8;
  const innerW = width - padL, innerH = height - padB - padT;
  const gw = innerW / groups.length;
  const bw = Math.max(2, Math.min(18, (gw - 16) / series.length - 6));
  const y = (v: number) => padT + innerH - v * innerH;
  return (
    <div ref={ref} className="chart-box">
      <svg className="chart" width={width} height={height} role="img" aria-label="Precision, recall and F1 per model">
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <line x1={padL} x2={width} y1={y(t)} y2={y(t)} stroke="var(--border-default)" />
            <text x={0} y={y(t) + 4}>{t.toFixed(1)}</text>
          </g>
        ))}
        {groups.map((g, gi) => {
          const groupW = series.length * bw + (series.length - 1) * 6;
          const gx = padL + gi * gw + (gw - groupW) / 2;
          return (
            <g key={g}>
              {series.map((s, si) => {
                const v = Math.max(0, Math.min(1, s.values[gi] ?? 0));
                return (
                  <rect key={s.key} x={gx + si * (bw + 6)} y={y(v)} width={bw} height={Math.max(1, v * innerH)} rx={3} fill={s.color}
                    opacity={hover && (hover.g !== gi || hover.s !== si) ? 0.55 : 1}
                    onMouseEnter={() => setHover({ g: gi, s: si })} onMouseLeave={() => setHover(null)} />
                );
              })}
              <text className="axis-strong" x={padL + gi * gw + gw / 2} y={height - 6} textAnchor="middle">{g}</text>
            </g>
          );
        })}
      </svg>
      {hover ? (
        <div className="chart-tip" style={{ left: padL + hover.g * gw + gw / 2, top: y(series[hover.s].values[hover.g] ?? 0) }}>
          {series[hover.s].label} · {groups[hover.g]} {(series[hover.s].values[hover.g] ?? 0).toFixed(3)}
        </div>
      ) : null}
    </div>
  );
}
