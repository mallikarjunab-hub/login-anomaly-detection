"use client";

import { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { Bell, CircleCheck, CircleX, LoaderCircle, Search } from "lucide-react";
import { api } from "@/lib/api";
import { useSummary } from "@/lib/hooks";
import { fmtRelative } from "@/lib/format";
import type { Job } from "@/lib/types";
import { useHeaderValue } from "./PageHeader";

/** Figma: Top bar (Breadcrumb + Title, search, notifications). */
export function TopBar() {
  const { crumb, title } = useHeaderValue();
  const router = useRouter();
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const summary = useSummary();
  const running = summary?.jobs_running?.length ?? 0;
  const boxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    api.jobs(undefined, 6).then(setJobs).catch(() => setJobs([]));
    const close = (e: MouseEvent) => { if (!boxRef.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("mousedown", close); document.removeEventListener("keydown", esc); };
  }, [open]);

  return (
    <header className="topbar">
      <div className="topbar-heading">
        <span className="t-caption-strong c-muted">{crumb}</span>
        <h1 className="t-page-title ellipsis" style={{ margin: 0 }}>{title}</h1>
      </div>
      <form className="search" role="search" onSubmit={(e) => {
        e.preventDefault();
        const v = q.trim();
        router.push(v ? `/detections/?search=${encodeURIComponent(v)}` : "/detections/");
      }}>
        <Search size={16} aria-hidden />
        <input aria-label="Search user token or masked IP" placeholder="Search user token or masked IP…" value={q} onChange={(e) => setQ(e.target.value)} maxLength={64} />
      </form>
      <div ref={boxRef} style={{ position: "relative" }}>
        <button type="button" className="icon-btn" aria-label={`Background jobs${running ? ` (${running} running)` : ""}`} aria-expanded={open} onClick={() => setOpen((o) => !o)}>
          <Bell size={18} />
          {running ? <span className="dot" aria-hidden /> : null}
        </button>
        {open ? (
          <div className="popover" role="dialog" aria-label="Background jobs">
            <div className="t-section">Background jobs</div>
            {!jobs ? <div className="t-small c-secondary">Loading…</div>
              : jobs.length === 0 ? <div className="t-small c-secondary">No training or detection jobs yet.</div>
              : jobs.map((j) => {
                const last = j.progress?.[j.progress.length - 1];
                return (
                  <div key={j.id} className="hstack" style={{ alignItems: "flex-start" }}>
                    {j.status === "succeeded" ? <CircleCheck size={16} color="var(--status-normal)" />
                      : j.status === "failed" ? <CircleX size={16} color="var(--status-suspicious)" />
                      : <LoaderCircle size={16} className="spin" color="var(--brand-primary)" />}
                    <div className="grow">
                      <div className="t-small-strong">{j.kind === "training" ? "Model training" : "Detection run"} · {j.status}</div>
                      <div className="t-caption c-secondary ellipsis">{j.error ?? last?.stage ?? "Queued"} · {fmtRelative(j.created_at)}</div>
                    </div>
                  </div>
                );
              })}
          </div>
        ) : null}
      </div>
    </header>
  );
}
