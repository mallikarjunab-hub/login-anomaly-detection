import type { ReactNode } from "react";

export type Tone = "brand" | "success" | "danger" | "warning" | "review";

/** Figma: Stat card (Tone=Brand | Success | Danger | Warning | Review). */
export function StatCard({ label, value, note, icon, tone }: { label: string; value: ReactNode; note?: ReactNode; icon: ReactNode; tone: Tone }) {
  return (
    <section className="card stat">
      <div className="stat-top">
        <span className="stat-label">{label}</span>
        <span className={`icon-tile tone-${tone}`} aria-hidden>{icon}</span>
      </div>
      <div className="t-stat tabular">{value}</div>
      {note ? <div className="t-caption c-muted">{note}</div> : null}
    </section>
  );
}
