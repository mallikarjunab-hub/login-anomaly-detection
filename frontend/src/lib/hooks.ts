"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type ServerLimits } from "./api";
import type { Job, Summary } from "./types";

export interface AsyncState<T> {
  data: T | undefined;
  error: ApiError | Error | undefined;
  loading: boolean;
  reload: () => void;
}

/** Fetch on mount and whenever `deps` change. Pass `enabled=false` to wait for prerequisites. */
export function useAsync<T>(fn: () => Promise<T>, deps: unknown[], enabled = true): AsyncState<T> {
  const [tick, setTick] = useState(0);
  // Results are tagged with the request they answer, so "loading" and a stale error are derived during render
  // instead of being reset from the effect. The last data stays visible while a new request runs.
  const [result, setResult] = useState<{ key: string | null; data?: T; error?: ApiError | Error }>({ key: null });
  const key = enabled ? JSON.stringify([...deps, tick]) : null;
  const fnRef = useRef(fn);
  useEffect(() => { fnRef.current = fn; });

  useEffect(() => {
    if (key === null) return;
    let cancelled = false;
    fnRef.current().then(
      (d) => { if (!cancelled) setResult({ key, data: d }); },
      (e: ApiError | Error) => { if (!cancelled) setResult((r) => ({ key, data: r.data, error: e })); },
    );
    return () => { cancelled = true; };
  }, [key]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  const settled = key !== null && result.key === key;
  return { data: result.data, error: settled ? result.error : undefined, loading: key !== null && !settled, reload };
}

/** Poll a background job until it finishes. */
export function useJob(jobId: string | null, onDone?: (job: Job) => void): Job | null {
  const [state, setState] = useState<{ id: string; job: Job } | null>(null);
  const doneRef = useRef(onDone);
  useEffect(() => { doneRef.current = onDone; });

  useEffect(() => {
    if (!jobId) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      try {
        const j = await api.job(jobId);
        if (stopped) return;
        setState({ id: jobId, job: j });
        if (j.status === "succeeded" || j.status === "failed") { doneRef.current?.(j); return; }
      } catch { /* transient: keep polling */ }
      if (!stopped) timer = setTimeout(tick, 1000);
    };
    tick();
    return () => { stopped = true; clearTimeout(timer); };
  }, [jobId]);

  return jobId && state?.id === jobId ? state.job : null;
}

// ---- shared summary (sidebar, top bar, pages) with a tiny pub/sub so any page can refresh it
type SummaryListener = (s: Summary | undefined) => void;
let summaryCache: Summary | undefined;
const summaryListeners = new Set<SummaryListener>();

export async function refreshSummary(): Promise<Summary | undefined> {
  try {
    summaryCache = await api.summary();
  } catch {
    /* auth gate handles 401 */
  }
  summaryListeners.forEach((fn) => fn(summaryCache));
  return summaryCache;
}

export function useSummary(): Summary | undefined {
  const [s, setS] = useState<Summary | undefined>(summaryCache);
  useEffect(() => {
    summaryListeners.add(setS);
    if (!summaryCache) refreshSummary();
    return () => { summaryListeners.delete(setS); };
  }, []);
  return s;
}

let limitsCache: ServerLimits | undefined;
/** The server's upload and password limits (undefined until loaded, or if /health is unreachable: the server still
 * enforces them, so the dashboard then simply skips its early checks). */
export function useServerLimits(): ServerLimits | undefined {
  const [l, setL] = useState<ServerLimits | undefined>(limitsCache);
  useEffect(() => {
    if (limitsCache) return;
    let live = true;
    api.health().then((h) => { limitsCache = h.limits; if (live) setL(h.limits); }).catch(() => {});
    return () => { live = false; };
  }, []);
  return l;
}

export function useDebounced<T>(value: T, ms = 300): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}
