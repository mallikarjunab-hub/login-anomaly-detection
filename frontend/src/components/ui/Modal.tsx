"use client";

import { useEffect, useRef, type ReactNode } from "react";
import { X } from "lucide-react";

/** Dialog built from Card tokens; closes on Escape / overlay click, moves focus in, keeps Tab inside, restores focus on close. */
export function Modal({ title, subtitle, onClose, children, actions, width = 480 }: {
  title: string; subtitle?: ReactNode; onClose: () => void; children: ReactNode; actions?: ReactNode; width?: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const prev = document.activeElement as HTMLElement | null;
    const first = ref.current?.querySelector<HTMLElement>("input, select, textarea, button:not([data-close])");
    first?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") { onClose(); return; }
      if (e.key !== "Tab" || !ref.current) return;
      // keep Tab / Shift+Tab inside the dialog: the page behind it is inert while it is open
      const items = [...ref.current.querySelectorAll<HTMLElement>(
        "a[href], button:not([disabled]), input:not([disabled]):not([type=hidden]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex='-1'])",
      )].filter((el) => !el.closest("[hidden]"));
      if (!items.length) return;
      const first = items[0], last = items[items.length - 1];
      const inside = ref.current.contains(document.activeElement);
      if (e.shiftKey && (document.activeElement === first || !inside)) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && (document.activeElement === last || !inside)) { e.preventDefault(); first.focus(); }
    };
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("keydown", onKey); prev?.focus?.(); };
  }, [onClose]);
  return (
    <div className="overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div ref={ref} className="modal" role="dialog" aria-modal="true" aria-labelledby="modal-title" style={{ maxWidth: width }}>
        <div className="modal-header">
          <div className="grow">
            <h2 id="modal-title" className="t-card-title" style={{ margin: 0 }}>{title}</h2>
            {subtitle ? <div className="card-subtitle" style={{ marginTop: 2 }}>{subtitle}</div> : null}
          </div>
          <button type="button" data-close className="icon-btn" style={{ width: 32, height: 32, border: 0 }} onClick={onClose} aria-label="Close dialog"><X size={18} /></button>
        </div>
        {children}
        {actions ? <div className="modal-actions">{actions}</div> : null}
      </div>
    </div>
  );
}
