"use client";

import { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Activity, CircleCheck, Clock, Download, Filter, Globe, MapPin, Monitor, ShieldCheck, TriangleAlert, User, X } from "lucide-react";
import { api, saveBlob } from "@/lib/api";
import { useAsync, useDebounced } from "@/lib/hooks";
import { capitalize, fmtDateTime, fmtLocation, fmtDateTimeLong, fmtInt, fmtScore } from "@/lib/format";
import type { ResultRecord, Run } from "@/lib/types";
import type { ResultQuery } from "@/lib/api";
import { usePageHeader } from "@/components/layout/PageHeader";
import { Card, CardHeader } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { Chip } from "@/components/ui/Chip";
import { SelectField, TextField } from "@/components/ui/Field";
import { StatusBadge } from "@/components/ui/Badge";
import { Notice } from "@/components/ui/Notice";
import { Meter, ScoreBar } from "@/components/ui/Score";
import { EmptyState, ErrorState, LoadingCard, Skeleton } from "@/components/ui/States";
import { useToast } from "@/components/ui/Toast";
import { runLabel, useSelectedRun } from "@/components/features/useRuns";

type Filter = "all" | "suspicious" | "review" | "normal" | "insufficient";
const PAGE = 10;
const SORTS = [
  { value: "score_desc", label: "Final score ↓" },
  { value: "score_asc", label: "Final score ↑" },
  { value: "time_desc", label: "Newest first" },
  { value: "time_asc", label: "Oldest first" },
];

export default function DetectionsPage() {
  return <Suspense><Detections /></Suspense>;
}

function Detections() {
  usePageHeader("Analysis", "Detections");
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const toast = useToast();
  const { runs, runId, run, select } = useSelectedRun();
  const search = params.get("search") ?? "";
  const userFilter = params.get("user") ?? "";
  const recordParam = Number(params.get("record")) || null;

  const [filter, setFilter] = useState<Filter>("suspicious");
  const [minScore, setMinScore] = useState("");
  const [sort, setSort] = useState<NonNullable<ResultQuery["sort"]>>("score_desc");
  // The page index belongs to one filter combination: changing any filter starts again at page 0.
  const [paging, setPaging] = useState<{ key: string; page: number }>({ key: "", page: 0 });
  const [exporting, setExporting] = useState(false);
  const min = useDebounced(minScore, 400);
  const minNum = min.trim() === "" ? undefined : Number(min);
  const minInvalid = minNum !== undefined && (Number.isNaN(minNum) || minNum < 0 || minNum > 1);

  const pagingKey = JSON.stringify([filter, min, sort, runId, search, userFilter]);
  const page = paging.key === pagingKey ? paging.page : 0;
  const setPage = (fn: (p: number) => number) => setPaging({ key: pagingKey, page: fn(page) });
  // A new search or user filter shows all classifications (adjusting state during render, as React recommends).
  const searchKey = `${search}|${userFilter}`;
  const [seenSearch, setSeenSearch] = useState(searchKey);
  if (seenSearch !== searchKey) {
    setSeenSearch(searchKey);
    if (search || userFilter) setFilter("all");
  }

  const dash = useAsync(() => api.dashboard(runId as number), [runId], runId !== null);
  const query: ResultQuery = {
    classification: filter === "suspicious" || filter === "review" || filter === "normal" ? filter : undefined,
    history_status: filter === "insufficient" ? "insufficient" : undefined,
    min_score: minInvalid ? undefined : minNum,
    search: search || undefined,
    user_token: userFilter || undefined,
    sort, limit: PAGE, offset: page * PAGE,
  };
  const results = useAsync(() => api.results(runId as number, query), [runId, JSON.stringify(query)], runId !== null);

  const setParam = (k: string, v: string | null) => {
    const next = new URLSearchParams(params.toString());
    if (v === null) next.delete(k); else next.set(k, v);
    router.replace(`${pathname}?${next.toString()}`, { scroll: false });
  };

  if (runs.error) return <Card><ErrorState error={runs.error} onRetry={runs.reload} /></Card>;
  if (runs.data && runs.data.length === 0) {
    return <Card><EmptyState title="No detection runs yet" text="Run detection from the Overview page after training a model." action={<Link className="btn btn-primary" href="/">Go to overview</Link>} /></Card>;
  }

  const o = dash.data?.overview;
  const counts: Record<Filter, number | undefined> = {
    all: o?.total_records, suspicious: o?.suspicious, review: o?.review, normal: o?.normal, insufficient: o?.insufficient_history_records,
  };
  const labels: Record<Filter, string> = { all: "All", suspicious: "Suspicious", review: "Review", normal: "Normal", insufficient: "Insufficient history" };
  const titles: Record<Filter, string> = { all: "All scored logins", suspicious: "Suspicious logins", review: "Logins to review (unusual hour)", normal: "Normal logins", insufficient: "Logins with insufficient history" };
  const total = results.data?.total ?? 0;
  const items = results.data?.items ?? [];
  const sortLabel = SORTS.find((s) => s.value === sort)?.label.toLowerCase() ?? "";

  return (
    <>
      <div className="toolbar" style={{ alignItems: "flex-end" }}>
        <div className="hstack-8 wrap" style={{ paddingBottom: 4 }}>
          <Filter size={18} color="var(--text-secondary)" aria-hidden />
          {(Object.keys(labels) as Filter[]).map((f) => (
            <Chip key={f} selected={filter === f} onClick={() => setFilter(f)}>{labels[f]}{counts[f] !== undefined ? ` · ${fmtInt(counts[f])}` : ""}</Chip>
          ))}
        </div>
        <div className="toolbar-end">
          <div style={{ width: 140 }}>
            <TextField label="Min. final score" inputMode="decimal" placeholder="0.00" value={minScore} onChange={(e) => setMinScore(e.target.value)} error={minInvalid ? "0 – 1" : null} />
          </div>
          <div style={{ width: 160 }}>
            <SelectField label="Sort" value={sort} onChange={(e) => setSort(e.target.value as typeof sort)} options={SORTS} />
          </div>
          <Button icon={<Download size={16} />} loading={exporting} disabled={!runId} onClick={async () => {
            setExporting(true);
            try { await api.exportCsv(runId as number, filter === "suspicious" || filter === "review" || filter === "normal" ? filter : undefined); } catch (e) { toast.error(e); } finally { setExporting(false); }
          }}>Export CSV</Button>
        </div>
      </div>

      {search || userFilter ? (
        <div className="hstack-8">
          {search ? <Chip selected onClick={() => setParam("search", null)}>Search: {search} <X size={14} aria-label="Clear search" /></Chip> : null}
          {userFilter ? <Chip selected onClick={() => setParam("user", null)}>User: {userFilter} <X size={14} aria-label="Clear user filter" /></Chip> : null}
        </div>
      ) : null}

      <div className={`row${recordParam ? " row-2-1" : ""}`}>
        <Card>
          <CardHeader title={titles[filter]} subtitle={filter === "review"
              ? "Normal to the model, but at an hour the user almost never logs in · lower severity, not alerts"
              : `Sorted by ${sortLabel} · click a row for details`}
            action={<>
              <label className="sr-only" htmlFor="det-run">Detection run</label>
              <select id="det-run" className="select" style={{ width: 230 }} value={runId ?? ""} onChange={(e) => select(Number(e.target.value))}>
                {(runs.data ?? []).map((r: Run) => <option key={r.id} value={r.id}>{runLabel(r)}</option>)}
              </select>
            </>} />
          {results.error ? <ErrorState error={results.error} onRetry={results.reload} />
            : results.loading && !results.data ? <div className="form-group">{Array.from({ length: 6 }, (_, i) => <Skeleton key={i} height={28} />)}</div>
            : items.length === 0 ? <EmptyState icon={<ShieldCheck size={20} />} title="No logins match these filters" text="Change the filter chips or lower the minimum score." />
            : (
              <div className="table-wrap" aria-busy={results.loading}>
                <table className="table">
                  <thead><tr><th>Time (UTC)</th><th>User token</th><th>Location</th>{recordParam ? null : <th>Device</th>}<th>Final score</th><th>Status</th></tr></thead>
                  <tbody>
                    {items.map((r) => (
                      <tr key={r.record_id} className={`clickable${recordParam === r.record_id ? " selected" : ""}`} tabIndex={0}
                        aria-selected={recordParam === r.record_id}
                        onClick={() => setParam("record", String(r.record_id))}
                        onKeyDown={(e) => { if (e.key === "Enter") setParam("record", String(r.record_id)); }}>
                        <td>{fmtDateTime(r.timestamp)}</td>
                        <td className="mono">{r.user_token}</td>
                        <td className="ellipsis" style={{ maxWidth: 150 }}>{fmtLocation(r.location)}</td>
                        {recordParam ? null : <td className="ellipsis" style={{ maxWidth: 160 }}>{r.device ?? "—"}</td>}
                        <td><ScoreBar value={r.final_anomaly_score} threshold={run?.threshold} /></td>
                        <td><StatusBadge classification={r.classification} history={r.history_status} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          {total > 0 ? (
            <div className="table-footer">
              <span className="grow">Showing {fmtInt(page * PAGE + 1)}–{fmtInt(Math.min(total, (page + 1) * PAGE))} of {fmtInt(total)} {filter === "all" ? "logins" : labels[filter].toLowerCase() + " logins"}</span>
              <Button disabled={page === 0} onClick={() => setPage((p) => p - 1)}>Previous</Button>
              <Button disabled={(page + 1) * PAGE >= total} onClick={() => setPage((p) => p + 1)}>Next</Button>
            </div>
          ) : null}
        </Card>
        {recordParam && runId ? <DetailPanel runId={runId} recordId={recordParam} datasetName={run?.dataset_name ?? null} onClose={() => setParam("record", null)} /> : null}
      </div>
    </>
  );
}

const FEATURE_LABELS: Record<string, string> = {
  country_new: "new country", location_new: "new location", device_new: "new device", browser_new: "new browser", ip_new: "new IP",
  hour_rarity: "rare hour", dow_rarity: "rare weekday", ip_subnet_new: "new network",
};

function DetailPanel({ runId, recordId, datasetName, onClose }: { runId: number; recordId: number; datasetName: string | null; onClose: () => void }) {
  const res = useAsync(() => api.result(runId, recordId), [runId, recordId]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && !document.querySelector("[role=dialog]")) onClose(); };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onClose]);
  const r = res.data;
  if (res.error) return <Card><ErrorState error={res.error} onRetry={res.reload} /></Card>;
  if (!r) return <LoadingCard lines={10} />;
  const alpha = r.run?.alpha ?? 0;
  const tau = r.run?.threshold ?? 0.5;
  const hybrid = r.isolation_forest_score !== null && r.autoencoder_score !== null;
  const rows: Array<[typeof User, string, React.ReactNode]> = [
    [User, "User token", <Link key="u" className="t-mono c-brand" href={`/users/?token=${encodeURIComponent(r.user_token)}`}>{r.user_token}</Link>],
    [Clock, "Timestamp", fmtDateTimeLong(r.timestamp)],
    [Globe, "IP address", <span key="ip" className="t-mono">{r.ip_address ? `${r.ip_address} (masked)` : "—"}</span>],
    [MapPin, "Location", fmtLocation(r.location)],
    [Monitor, "Device · browser", [r.device, r.browser].filter(Boolean).join(" · ") || "—"],
    [CircleCheck, "Login status", r.login_status ? capitalize(r.login_status) : "—"],
    [Activity, "User history", `${capitalize(r.history_status)} · ${fmtInt(r.user_logins_before_in_run ?? 0)} prior logins in run`],
  ];
  const isReview = r.classification === "review";
  const reasons = r.reasons.length ? r.reasons
    : r.classification === "normal" ? ["No contextual signal stood out for this login."]
    : ["No individual contextual signal stood out; the combination of features is unusual."];
  const verdict = isReview ? "no alert · unusual login hour → Review" : capitalize(r.classification);
  return (
    <Card className="sticky-panel" aria-labelledby="detail-title">
      <div className="card-header" style={{ alignItems: "flex-start" }}>
        <div className="card-titles">
          <h2 id="detail-title" className="t-card-title" style={{ margin: 0 }}>Login event #{r.record_id}</h2>
          <div className="card-subtitle">Source row {fmtInt(r.source_row)}{datasetName ? ` · ${datasetName}` : ""}</div>
        </div>
        <StatusBadge classification={r.classification} history={r.history_status} />
        <button type="button" className="icon-btn" style={{ width: 28, height: 28, border: 0 }} onClick={onClose} aria-label="Close details"><X size={16} /></button>
      </div>
      <div className="kv">
        {rows.map(([Icon, k, v]) => (
          <div key={k} style={{ display: "contents" }}>
            <Icon size={16} aria-hidden />
            <span className="kv-key">{k}</span>
            <span className="kv-val">{v}</span>
          </div>
        ))}
      </div>
      <hr className="divider" />
      <div className="form-group">
        <span className="t-overline c-muted">Anomaly scores</span>
        {r.isolation_forest_score !== null ? (
          <ScoreRow label="Isolation Forest score" color="var(--model-if)" value={r.isolation_forest_score} caption={`Raw −score_samples = ${r.isolation_forest_raw?.toFixed(3) ?? "—"}`} />
        ) : null}
        {r.autoencoder_score !== null ? (
          <ScoreRow label="Autoencoder reconstruction error" color="var(--model-ae)" value={r.autoencoder_score} caption={`Weighted error = ${r.autoencoder_reconstruction_error?.toFixed(3) ?? "—"}`} />
        ) : null}
        <ScoreRow label={hybrid ? "Final hybrid score" : "Final score"} color="var(--model-hybrid)" value={r.final_anomaly_score} threshold={tau}
          caption={`${hybrid ? `${alpha.toFixed(2)} × IF + ${(1 - alpha).toFixed(2)} × AE` : r.isolation_forest_score !== null ? "Isolation Forest only" : "Autoencoder only"} ${r.final_anomaly_score >= tau ? "≥" : "<"} τ ${fmtScore(tau)} → ${verdict}`} />
      </div>
      <hr className="divider" />
      <div className="form-group">
        <span className="t-overline c-muted">Contextual signals</span>
        {reasons.map((x, i) => (
          <div key={x} className={`signal${isReview && i === 0 ? " signal-review" : ""}`}>
            {isReview && i === 0 ? <Clock size={16} aria-hidden /> : <TriangleAlert size={16} aria-hidden />}<span>{capitalize(x)}</span>
          </div>
        ))}
        {r.ae_top_features.length ? (
          <div className="hstack-8 wrap">
            <span className="t-caption c-secondary">AE worst-reconstructed:</span>
            {r.ae_top_features.map((f) => <span key={f.feature} className="tag" title={`${FEATURE_LABELS[f.feature] ?? f.feature} · error ${f.squared_error}`}>{f.feature}</span>)}
          </div>
        ) : null}
        {r.note ? <span className="t-caption c-secondary">{r.note}</span> : null}
      </div>
      {isReview
        ? <Notice tone="review">Lower-severity Review item: flagged for its login hour, below the alert threshold. Check with the account owner if it repeats; no alert was raised and nothing is blocked.</Notice>
        : <Notice>Unusual behaviour, not a confirmed incident. Review with the account owner before acting; no automatic blocking is performed.</Notice>}
      <div className="form-group" style={{ gap: 8 }}>
        <Link className="btn btn-secondary btn-block" href={`/users/?token=${encodeURIComponent(r.user_token)}`}><User size={16} aria-hidden />Open user baseline</Link>
        <Button variant="primary" block icon={<Download size={16} />} onClick={() => exportRecord(r)}>Export record</Button>
      </div>
    </Card>
  );
}

function ScoreRow({ label, value, color, caption, threshold }: { label: string; value: number; color: string; caption: string; threshold?: number }) {
  return (
    <div className="form-group" style={{ gap: 6 }}>
      <div className="hstack">
        <span className="legend-item grow"><span className="swatch" style={{ background: color }} />{label}</span>
        <span className="t-mono-strong">{fmtScore(value)}</span>
      </div>
      <Meter value={value} color={color} threshold={threshold} label={label} />
      <span className="t-caption c-secondary">{caption}</span>
    </div>
  );
}

function exportRecord(r: ResultRecord) {
  const blob = new Blob([JSON.stringify(r, null, 2)], { type: "application/json" });
  saveBlob(blob, `login_event_${r.record_id}.json`);
}
