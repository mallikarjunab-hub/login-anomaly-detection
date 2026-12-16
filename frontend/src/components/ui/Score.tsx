import { fmtScore } from "@/lib/format";

/** Small bar + mono value, as in the Figma results tables. */
export function ScoreBar({ value, threshold }: { value: number; threshold?: number }) {
  const over = threshold !== undefined && value >= threshold;
  return (
    <span className="scorebar">
      <span className="scorebar-track" aria-hidden>
        <span className="scorebar-fill" style={{ display: "block", width: `${Math.max(2, Math.min(1, value) * 100)}%`, background: over ? "var(--status-suspicious)" : "var(--chart-normal)" }} />
      </span>
      <span className="t-mono-strong tabular">{fmtScore(value)}</span>
    </span>
  );
}

/** Full-width meter with a threshold tick (detail panel). */
export function Meter({ value, color, threshold, label }: { value: number; color: string; threshold?: number; label: string }) {
  return (
    <div className="meter" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={1} aria-valuenow={Number(value.toFixed(3))}
      aria-valuetext={`${fmtScore(value)}${threshold !== undefined ? `, threshold ${fmtScore(threshold)}` : ""}`}>
      <div className="meter-fill" style={{ width: `${Math.max(1, Math.min(1, value) * 100)}%`, background: color }} />
      {threshold !== undefined ? <div className="meter-tick" style={{ left: `calc(${threshold * 100}% - 1px)` }} title={`threshold ${fmtScore(threshold)}`} /> : null}
    </div>
  );
}
