"use client";

import { Suspense, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Activity, Calendar, Clock, Database, Download, Play, ShieldAlert, ShieldCheck } from "lucide-react";
import { api } from "@/lib/api";
import { useAsync } from "@/lib/hooks";
import { fmtDateTime, fmtInt, fmtLocation, fmtPct, fmtRange, fmtRate, fmtScore, hourLabel } from "@/lib/format";
import type { Dashboard } from "@/lib/types";
import { usePageHeader } from "@/components/layout/PageHeader";
import { Card, CardHeader } from "@/components/ui/Card";
import { StatCard } from "@/components/ui/StatCard";
import { Button } from "@/components/ui/Button";
import { Badge, StatusBadge } from "@/components/ui/Badge";
import { Legend, MODEL_COLORS } from "@/components/ui/Legend";
import { Notice } from "@/components/ui/Notice";
import { ScoreBar } from "@/components/ui/Score";
import { EmptyState, ErrorState, LoadingCard } from "@/components/ui/States";
import { useToast } from "@/components/ui/Toast";
import { StackedBars } from "@/components/charts/StackedBars";
import { Donut } from "@/components/charts/Donut";
import { AreaChart } from "@/components/charts/AreaChart";
import { RunDetectionModal } from "@/components/features/RunDetectionModal";
import { runLabel, useSelectedRun } from "@/components/features/useRuns";

export default function OverviewPage() {
  return <Suspense><Overview /></Suspense>;
}

function Overview() {
  usePageHeader("Analysis", "Overview");
  const router = useRouter();
  const toast = useToast();
  const { runs, runId, run, select } = useSelectedRun();
  const dash = useAsync(() => api.dashboard(runId as number), [runId], runId !== null);
  const [modal, setModal] = useState(false);
  const [exporting, setExporting] = useState(false);

  const openModal = <>{modal ? <RunDetectionModal onClose={() => setModal(false)} onDone={(id) => { setModal(false); runs.reload(); select(id); }} /> : null}</>;

  if (runs.error) return <Card><ErrorState error={runs.error} onRetry={runs.reload} /></Card>;
  if (runs.loading && !runs.data) return <><LoadingCard /><LoadingCard lines={6} /></>;
  if (runs.data && runs.data.length === 0) {
    return (
      <Card>
        <EmptyState icon={<Database size={20} />} title="No detection runs yet"
          text="Upload or generate a login dataset, train a model, then run detection to see the dashboard."
          action={<div className="hstack"><Link className="btn btn-secondary" href="/datasets/">Go to datasets</Link><Button variant="primary" icon={<Play size={16} />} onClick={() => setModal(true)}>Run detection</Button></div>} />
        {openModal}
      </Card>
    );
  }

  const d = dash.data;
  return (
    <>
      <div className="toolbar">
        <Calendar size={16} color="var(--text-secondary)" aria-hidden />
        <label className="sr-only" htmlFor="run-select">Detection run</label>
        <select id="run-select" className="select" style={{ width: "auto", minWidth: 240 }} value={runId ?? ""} onChange={(e) => select(Number(e.target.value))}>
          {(runs.data ?? []).map((r) => <option key={r.id} value={r.id}>{runLabel(r)}</option>)}
        </select>
        {d ? <span className="t-small c-secondary">{fmtRange(d.overview.time_start, d.overview.time_end)}</span> : null}
        {d?.evaluation ? <Badge tone="info">Labelled dataset</Badge> : null}
        <div className="toolbar-end">
          <Button icon={<Download size={16} />} loading={exporting} disabled={!runId} onClick={async () => {
            setExporting(true);
            try { await api.exportCsv(runId as number, "suspicious"); } catch (e) { toast.error(e); } finally { setExporting(false); }
          }}>Export CSV</Button>
          <Button variant="primary" icon={<Play size={16} />} onClick={() => setModal(true)}>Run detection</Button>
        </div>
      </div>
      {dash.error ? <Card><ErrorState error={dash.error} onRetry={dash.reload} /></Card>
        : !d ? <><div className="row row-stats">{[0, 1, 2, 3].map((i) => <LoadingCard key={i} lines={2} />)}</div><LoadingCard lines={8} /></>
        : <OverviewBody d={d} runKind={run?.kind} onOpen={(rid) => router.push(`/detections/?run=${runId}&record=${rid}`)} />}
      {openModal}
    </>
  );
}

function OverviewBody({ d, runKind, onOpen }: { d: Dashboard; runKind?: string; onOpen: (recordId: number) => void }) {
  const o = d.overview;
  const days = d.activity.by_date.length;
  const hours = useMemo(() => {
    const byHour = new Map(d.activity.by_hour.map((b) => [Number(b.bucket), b]));
    return Array.from({ length: 24 }, (_, h) => {
      const b = byHour.get(h);
      return { label: `${hourLabel(h)}–${hourLabel(h + 1)}`, normal: b?.normal ?? 0, suspicious: b?.suspicious ?? 0, tick: h % 3 === 0 ? `${String(h).padStart(2, "0")}:00` : undefined };
    });
  }, [d.activity.by_hour]);
  const share = (from: number, to: number) => {
    const xs = hours.slice(from, to);
    const t = xs.reduce((s, x) => s + x.normal + x.suspicious, 0);
    return t ? (xs.reduce((s, x) => s + x.suspicious, 0) / t) * 100 : 0;
  };
  const daily = d.activity.by_date.map((b) => ({ date: String(b.bucket), total: b.total, suspicious: b.suspicious }));
  const meanSusp = daily.length ? daily.reduce((s, x) => s + x.suspicious, 0) / daily.length : 0;
  const markerMin = Math.max(3, Math.ceil(meanSusp * 2));
  const normal = o.normal;

  return (
    <>
      <div className="row row-stats">
        <StatCard tone="brand" icon={<Activity size={18} />} label="Total login records analysed" value={fmtInt(o.total_records)} note={`${fmtInt(o.users)} users · ${days} days`} />
        <StatCard tone="success" icon={<ShieldCheck size={18} />} label="Normal login activities" value={fmtInt(normal)} note={`${fmtPct((normal / Math.max(1, o.total_records)) * 100)} of all records`} />
        <StatCard tone="danger" icon={<ShieldAlert size={18} />} label="Suspicious login activities" value={fmtInt(o.suspicious)} note={`Across ${fmtInt(o.users_with_suspicious_activity)} users · review queue`} />
        <StatCard tone="review" icon={<Clock size={18} />} label="Flagged for review" value={fmtInt(o.review ?? 0)} note="Unusual login hour only · not an alert" />
      </div>

      <div className="row row-2-1">
        <Card>
          <CardHeader title="Login activity by time of day" subtitle={`All ${fmtInt(o.total_records)} logins by hour (UTC) · stacked normal vs suspicious`} />
          <Legend items={[{ label: "Normal", color: "var(--chart-normal)" }, { label: "Suspicious", color: "var(--status-suspicious)" }]} />
          <StackedBars data={hours} ariaLabel="Logins by hour of day, normal and suspicious" />
          <div className="t-caption c-secondary">
            Hover a bar for exact counts. Off-hours (00–05h) suspicious share: {fmtPct(share(0, 6), 1)} of logins vs {fmtPct(share(9, 18), 1)} in business hours.
          </div>
        </Card>
        <Card>
          <CardHeader title="Normal vs suspicious" subtitle="Hybrid classification of this run" />
          <Donut normal={normal} suspicious={o.suspicious} review={o.review ?? 0} centerValue={fmtPct(o.suspicious_pct)} centerLabel="suspicious" />
          <div className="form-group">
            {[
              { label: "Normal", color: "var(--chart-normal)", v: normal },
              { label: "Suspicious", color: "var(--status-suspicious)", v: o.suspicious },
              { label: "Review (unusual login hour)", color: "var(--status-review)", v: o.review ?? 0 },
              { label: "Insufficient history (not auto-flagged)", color: "var(--status-warning)", v: o.insufficient_history_records },
            ].map((x) => (
              <div key={x.label} className="hstack t-caption c-secondary">
                <span className="swatch" style={{ background: x.color }} />
                <span className="grow">{x.label}</span>
                <span className="t-small-strong c-primary tabular">{fmtInt(x.v)}</span>
              </div>
            ))}
          </div>
        </Card>
      </div>

      <div className="row row-2-1">
        <Card>
          <CardHeader title="Daily login volume" subtitle={`Login frequency per day · red markers = days with ≥ ${markerMin} suspicious logins`} />
          <AreaChart data={daily} markerMin={markerMin} />
          <div className="t-caption c-secondary">
            Mean {d.activity.frequency.mean_logins_per_user_per_day.toFixed(1)} logins per user per day · median {fmtInt(d.activity.frequency.median_logins_per_user)} logins per user in this run.
          </div>
        </Card>
        <EvaluationCard d={d} runKind={runKind} />
      </div>

      <Card>
        <CardHeader title="Most anomalous logins" subtitle="Highest final hybrid scores in this run · identifiers pseudonymised"
          action={<Link className="btn btn-secondary" href={`/detections/?run=${o.run_id}`}>View all detections</Link>} />
        <Notice>&ldquo;Suspicious&rdquo; marks behaviour that deviates from the user&rsquo;s learned baseline. It is not a confirmed security incident.</Notice>
        {d.top_suspicious.length === 0 ? <EmptyState icon={<ShieldCheck size={20} />} title="No suspicious logins in this run" /> : (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Time (UTC)</th><th>User token</th><th>Masked IP</th><th>Location</th><th>Device · browser</th><th>IF / AE</th><th>Final score</th><th>Status</th></tr></thead>
              <tbody>
                {d.top_suspicious.slice(0, 8).map((r) => (
                  <tr key={r.record_id} className="clickable" tabIndex={0} onClick={() => onOpen(r.record_id)} onKeyDown={(e) => { if (e.key === "Enter") onOpen(r.record_id); }}>
                    <td>{fmtDateTime(r.timestamp)}</td>
                    <td className="mono">{r.user_token}</td>
                    <td className="mono">{r.ip_address ?? "—"}</td>
                    <td>{fmtLocation(r.location)}</td>
                    <td>{[r.device, r.browser].filter(Boolean).join(" · ") || "—"}</td>
                    <td className="mono">{r.isolation_forest_score?.toFixed(2) ?? "—"} / {r.autoencoder_score?.toFixed(2) ?? "—"}</td>
                    <td><ScoreBar value={r.final_anomaly_score} threshold={o.threshold} /></td>
                    <td><StatusBadge classification={r.classification} history={r.history_status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}

function EvaluationCard({ d, runKind }: { d: Dashboard; runKind?: string }) {
  const ev = d.evaluation;
  const rows = (ev?.table ?? []).filter((r) => r.key in MODEL_COLORS);
  const best = Math.max(0, ...rows.filter((r) => r.key !== "hybrid").map((r) => r.f1));
  const hybrid = rows.find((r) => r.key === "hybrid");
  const gain = hybrid ? hybrid.f1 - best : 0;
  return (
    <Card>
      <CardHeader title="Model evaluation" subtitle={ev ? `This run’s labelled records${runKind === "training" ? ` · ${ev.split} split` : ""}, all models` : "Needs a labelled dataset"}
        action={<Link className="btn btn-secondary" href="/models/">Details</Link>} />
      {!ev ? (
        <EmptyState title="No ground-truth labels" text="Precision, recall and F1 appear here when the scored dataset has a label column. Test-split results are under Models & evaluation." />
      ) : (
        <>
          {rows.map((r) => (
            <div key={r.key} className="form-group" style={{ gap: 6 }}>
              <div className="hstack">
                <span className="legend-item grow"><span className="swatch" style={{ background: MODEL_COLORS[r.key] }} />{r.model}</span>
                <span className={`t-mono-strong${r.key === "hybrid" ? " c-hybrid" : ""}`}>F1 {fmtScore(r.f1)}</span>
              </div>
              <div className="progress"><div className="progress-fill" style={{ width: `${r.f1 * 100}%`, background: MODEL_COLORS[r.key] }} /></div>
              <span className="t-caption c-secondary">Precision {fmtScore(r.precision)} · Recall {fmtScore(r.recall)} · FPR {fmtRate(r.false_positive_rate)}</span>
            </div>
          ))}
          {hybrid ? (
            <Notice tone={gain >= -0.0005 ? "success" : "warning"}>
              {Math.abs(gain) < 0.0005 ? "Hybrid matches the best single model on this run"
                : gain > 0 ? `Hybrid F1 is +${gain.toFixed(3)} above the best single model on this run`
                : `Hybrid F1 is ${gain.toFixed(3)} below the best single model on this run`}
            </Notice>
          ) : null}
        </>
      )}
    </Card>
  );
}
