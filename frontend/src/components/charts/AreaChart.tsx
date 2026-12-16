"use client";

import { useState } from "react";
import { fmtInt, fmtShortDate } from "@/lib/format";
import { fmtTick, niceMax, useWidth } from "./useWidth";

export interface DayDatum { date: string; total: number; suspicious: number }

/** Daily login volume with red markers for days with many suspicious logins. Figma: "Daily login volume". */
export function AreaChart({ data, markerMin, height = 180 }: { data: DayDatum[]; markerMin: number; height?: number }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const padL = 36, padB = 24, padT = 10;
  const innerW = width - padL - 4, innerH = height - padB - padT;
  const max = niceMax(Math.max(1, ...data.map((d) => d.total)));
  const x = (i: number) => padL + (data.length <= 1 ? innerW / 2 : (i / (data.length - 1)) * innerW);
  const y = (v: number) => padT + innerH - (v / max) * innerH;
  const line = data.map((d, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(d.total).toFixed(1)}`).join(" ");
  const area = data.length ? `${line} L${x(data.length - 1)} ${y(0)} L${x(0)} ${y(0)} Z` : "";
  const tickEvery = Math.max(1, Math.ceil(data.length / 5));
  return (
    <div ref={ref} className="chart-box" onMouseLeave={() => setHover(null)}>
      <svg className="chart" width={width} height={height} role="img" aria-label="Logins per day"
        onMouseMove={(e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const px = e.clientX - r.left;
          if (!data.length) return;
          const i = Math.round(((px - padL) / innerW) * (data.length - 1));
          setHover(Math.max(0, Math.min(data.length - 1, i)));
        }}>
        {[0, max / 4, max / 2, (3 * max) / 4, max].map((t) => (
          <g key={t}>
            <line x1={padL} x2={width} y1={y(t)} y2={y(t)} stroke="var(--border-default)" />
            <text x={0} y={y(t) + 4}>{fmtTick(Math.round(t))}</text>
          </g>
        ))}
        <path d={area} fill="var(--brand-primary)" opacity={0.12} />
        <path d={line} fill="none" stroke="var(--brand-primary)" strokeWidth={2} strokeLinejoin="round" />
        {data.map((d, i) => (d.suspicious >= markerMin ? (
          <circle key={d.date} cx={x(i)} cy={y(d.total)} r={4} fill="var(--status-suspicious)" stroke="var(--bg-surface)" strokeWidth={1.5} />
        ) : null))}
        {data.map((d, i) => (i % tickEvery === 0 ? <text key={`t${d.date}`} x={x(i)} y={height - 6} textAnchor="middle">{fmtShortDate(d.date)}</text> : null))}
        {hover !== null ? <line x1={x(hover)} x2={x(hover)} y1={padT} y2={padT + innerH} stroke="var(--border-strong)" /> : null}
      </svg>
      {hover !== null && data[hover] ? (
        <div className="chart-tip" style={{ left: x(hover), top: y(data[hover].total) }}>
          {fmtShortDate(data[hover].date)} · {fmtInt(data[hover].total)} logins · {fmtInt(data[hover].suspicious)} suspicious
        </div>
      ) : null}
    </div>
  );
}
