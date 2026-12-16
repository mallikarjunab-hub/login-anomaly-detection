"use client";

import { useState } from "react";
import { fmtInt } from "@/lib/format";
import { fmtTick, niceMax, useWidth } from "./useWidth";

export interface StackDatum { label: string; normal: number; suspicious: number; tick?: string }

/** Normal (grey) + suspicious (red) stacked columns. Figma: "Login activity by time of day". */
export function StackedBars({ data, height = 200, ariaLabel }: { data: StackDatum[]; height?: number; ariaLabel: string }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const padL = 36, padB = 24, padT = 8;
  const innerW = width - padL, innerH = height - padB - padT;
  const max = niceMax(Math.max(1, ...data.map((d) => d.normal + d.suspicious)));
  const ticks = [0, max / 4, max / 2, (3 * max) / 4, max];
  const slot = innerW / Math.max(1, data.length);
  const bw = Math.max(4, Math.min(22, slot * 0.62));
  const y = (v: number) => padT + innerH - (v / max) * innerH;
  return (
    <div ref={ref} className="chart-box">
      <svg className="chart" width={width} height={height} role="img" aria-label={ariaLabel}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={padL} x2={width} y1={y(t)} y2={y(t)} stroke="var(--border-default)" />
            <text x={0} y={y(t) + 4}>{fmtTick(Math.round(t))}</text>
          </g>
        ))}
        {data.map((d, i) => {
          const x = padL + i * slot + (slot - bw) / 2;
          const hn = (d.normal / max) * innerH;
          const hs = d.suspicious > 0 ? Math.max(2, (d.suspicious / max) * innerH) : 0;
          return (
            <g key={d.label} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
              <rect x={padL + i * slot} y={padT} width={slot} height={innerH} fill="transparent" />
              <rect x={x} y={padT + innerH - hn} width={bw} height={hn} rx={2} fill="var(--chart-normal)" opacity={hover === null || hover === i ? 1 : 0.6} />
              {hs > 0 ? <rect x={x} y={padT + innerH - hn - hs} width={bw} height={hs} rx={2} fill="var(--status-suspicious)" /> : null}
              {d.tick ? <text x={x + bw / 2} y={height - 6} textAnchor="middle">{d.tick}</text> : null}
            </g>
          );
        })}
      </svg>
      {hover !== null && data[hover] ? (
        <div className="chart-tip" style={{ left: padL + hover * slot + slot / 2, top: y(data[hover].normal + data[hover].suspicious) }}>
          {data[hover].label} · {fmtInt(data[hover].normal + data[hover].suspicious)} logins · {fmtInt(data[hover].suspicious)} suspicious
        </div>
      ) : null}
    </div>
  );
}
