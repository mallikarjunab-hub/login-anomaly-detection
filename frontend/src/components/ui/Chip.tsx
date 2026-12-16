import type { ReactNode } from "react";

/** Figma: Chip (Selected=true | false) — a toggle used for filters. */
export function Chip({ selected, onClick, children }: { selected: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button type="button" className="chip" aria-pressed={selected} onClick={onClick}>
      {children}
    </button>
  );
}
