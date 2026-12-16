"use client";

import { useMemo } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { api } from "@/lib/api";
import { useAsync } from "@/lib/hooks";
import type { Run } from "@/lib/types";

/** The detection run a page shows: `?run=<id>` if present, else the most recent run. */
export function useSelectedRun() {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const runs = useAsync(() => api.runs(), []);
  const requested = Number(params.get("run")) || null;
  // Default: the most recent *detection* run (what the analyst works on), as /api/summary's latest_run_id does.
  // Training runs only score the training dataset; training a model to compare it must not change this view.
  const fallback = runs.data?.find((r) => r.kind === "detection") ?? runs.data?.[0];
  const runId = requested ?? fallback?.id ?? null;
  const run: Run | undefined = useMemo(() => runs.data?.find((r) => r.id === runId), [runs.data, runId]);
  const select = (id: number) => {
    const next = new URLSearchParams(params.toString());
    next.set("run", String(id));
    next.delete("record");
    router.replace(`${pathname}?${next.toString()}`);
  };
  return { runs, runId, run, select };
}

export function runLabel(r: Run): string {
  return `Run #${r.id} · ${r.dataset_name ?? `dataset ${r.dataset_id}`}`;
}
