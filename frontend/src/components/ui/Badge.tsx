import type { ReactNode } from "react";
import type { Classification, HistoryStatus } from "@/lib/types";

export type BadgeTone = "suspicious" | "normal" | "neutral" | "warning" | "info" | "review";

/** Figma: Badge (Status=Suspicious | Normal | Insufficient history | Warning | Info | Review). */
export function Badge({ tone, children }: { tone: BadgeTone; children: ReactNode }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

export function StatusBadge({ classification, history }: { classification: Classification; history?: HistoryStatus }) {
  if (classification === "suspicious") return <Badge tone="suspicious">Suspicious</Badge>;
  if (classification === "review") return <Badge tone="review">Review</Badge>;
  if (history === "insufficient") return <Badge tone="neutral">Insufficient history</Badge>;
  return <Badge tone="normal">Normal</Badge>;
}
