import type { ReactNode } from "react";
import { CircleCheck, Clock, Info, TriangleAlert } from "lucide-react";

type Tone = "info" | "success" | "danger" | "warning" | "review";
const ICON = { info: Info, success: CircleCheck, danger: TriangleAlert, warning: TriangleAlert, review: Clock };

/** Tinted inline message used in Figma for disclaimers, verdicts and privacy notes. */
export function Notice({ tone = "info", children }: { tone?: Tone; children: ReactNode }) {
  const Icon = ICON[tone];
  return (
    <div className={`notice notice-${tone}`} role={tone === "danger" ? "alert" : undefined}>
      <Icon size={16} aria-hidden />
      <div>{children}</div>
    </div>
  );
}
