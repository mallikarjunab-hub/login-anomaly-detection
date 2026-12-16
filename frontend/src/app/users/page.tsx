"use client";

import { Suspense, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { CircleCheck, CircleX, Download, Globe, Info, MapPin, Monitor, Search, User, Users } from "lucide-react";
import { api, saveBlob } from "@/lib/api";
import { useAsync, useDebounced, useSummary } from "@/lib/hooks";
import { fmtDate, fmtDateTime, fmtLocation, fmtInt, fmtRate, fmtRelative, fmtScore, hourLabel } from "@/lib/format";
import type { ResultRecord, UserProfile } from "@/lib/types";
import { usePageHeader } from "@/components/layout/PageHeader";
import { Card, CardHeader } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { Badge, StatusBadge } from "@/components/ui/Badge";
import { Chip } from "@/components/ui/Chip";
import { Legend } from "@/components/ui/Legend";
import { EmptyState, ErrorState, LoadingCard } from "@/components/ui/States";

export default function UsersPage() {
  return <Suspense><UsersRouter /></Suspense>;
}

function UsersRouter() {
  const token = useSearchParams().get("token");
  return token ? <Profile token={token} /> : <UserList />;
}

const loc = fmtLocation;

// ------------------------------------------------------------------ list of users known to the active model
function UserList() {
  usePageHeader("Analysis", "User baselines");
  const router = useRouter();
  const summary = useSummary();
  const version = summary?.active_model?.version ?? null;
  const [q, setQ] = useState("");
  const [status, setStatus] = useState<"" | "established" | "insufficient">("");
  const [page, setPage] = useState(0);
  const dq = useDebounced(q, 300);
  const users = useAsync(() => api.users(version as string, { q: dq || undefined, history_status: status || undefined, limit: 20, offset: page * 20 }), [version, dq, status, page], !!version);
  if (summary && !version) return <Card><EmptyState icon={<Users size={20} />} title="No active model" text="Behavioural baselines are learned during training. Train a model first." action={<Link className="btn btn-primary" href="/models/">Go to models</Link>} /></Card>;
  const total = users.data?.total ?? 0;
  return (
    <Card>
      <CardHeader title="Users known to the active model" subtitle={`${version ?? "…"} · pseudonymised identifiers · click a user to open the baseline`} />
      <div className="toolbar">
        <div className="search" style={{ width: 280 }}>
          <Search size={16} aria-hidden />
          <input aria-label="Filter by user token" placeholder="Filter by user token…" value={q} maxLength={64} onChange={(e) => { setQ(e.target.value); setPage(0); }} />
        </div>
        {([["", "All"], ["established", "Established baseline"], ["insufficient", "Insufficient history"]] as const).map(([v, l]) => (
          <Chip key={v} selected={status === v} onClick={() => { setStatus(v); setPage(0); }}>{l}</Chip>
        ))}
      </div>
      {users.error ? <ErrorState error={users.error} onRetry={users.reload} /> : !users.data ? <LoadingCard lines={6} /> : users.data.items.length === 0 ? <EmptyState title="No users match" /> : (
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>User token</th><th>Baseline</th><th className="num">Logins</th><th className="num">Failed</th><th className="num">Devices</th><th className="num">Locations</th><th className="num">IPs</th><th>Last seen</th></tr></thead>
            <tbody>
              {users.data.items.map((u) => (
                <tr key={u.user_token} className="clickable" tabIndex={0} onClick={() => router.push(`/users/?token=${encodeURIComponent(u.user_token)}`)}
                  onKeyDown={(e) => { if (e.key === "Enter") router.push(`/users/?token=${encodeURIComponent(u.user_token)}`); }}>
                  <td className="mono">{u.user_token}</td>
                  <td>{u.history_status === "established" ? <Badge tone="normal">Established</Badge> : <Badge tone="neutral">Insufficient history</Badge>}</td>
                  <td className="num mono">{fmtInt(u.total_logins)}</td>
                  <td className="num mono">{fmtInt(u.failed_logins)}</td>
                  <td className="num mono">{u.distinct_devices}</td>
                  <td className="num mono">{u.distinct_locations}</td>
                  <td className="num mono">{u.distinct_ips}</td>
                  <td className="c-secondary">{fmtRelative(u.last_seen)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {total > 20 ? (
        <div className="table-footer">
          <span className="grow">Showing {page * 20 + 1}–{Math.min(total, (page + 1) * 20)} of {fmtInt(total)} users</span>
          <Button disabled={page === 0} onClick={() => setPage((p) => p - 1)}>Previous</Button>
          <Button disabled={(page + 1) * 20 >= total} onClick={() => setPage((p) => p + 1)}>Next</Button>
        </div>
      ) : null}
    </Card>
  );
}

// ------------------------------------------------------------------ one user's baseline (FR-04)
function Profile({ token }: { token: string }) {
  usePageHeader("Analysis · User baselines", token);
  const summary = useSummary();
  const version = summary?.active_model?.version ?? null;
  const runId = summary?.latest_run_id ?? null;
  const prof = useAsync(() => api.userProfile(version as string, token), [version, token], !!version);
  const recent = useAsync(() => api.results(runId as number, { user_token: token, sort: "time_desc", limit: 6 }), [runId, token], !!runId);
  const flagged = useAsync(() => api.results(runId as number, { user_token: token, classification: "suspicious", limit: 50 }), [runId, token], !!runId);
  const dash = useAsync(() => api.dashboard(runId as number), [runId], !!runId);

  if (prof.error) return <Card><ErrorState error={prof.error} onRetry={prof.reload} /></Card>;
  const p = prof.data;
  if (!p) return <><LoadingCard lines={2} /><LoadingCard lines={6} /></>;
  const susp = flagged.data?.items ?? [];
  const newValues = (field: "device" | "browser" | "location", known: Record<string, number>) =>
    Array.from(new Set(susp.map((r) => r[field]).filter((v): v is string => !!v && !(v in known))));
  const flaggedHours = new Set(susp.map((r) => new Date(`${r.timestamp}Z`).getUTCHours()));

  return (
    <>
      <Card>
        <div className="hstack" style={{ gap: 16, flexWrap: "wrap" }}>
          <span className="icon-tile tone-brand" style={{ width: 52, height: 52, borderRadius: 999 }} aria-hidden><User size={22} /></span>
          <div className="grow" style={{ minWidth: 260 }}>
            <div className="hstack-8 wrap">
              <span className="t-mono-strong">{p.user_token}</span>
              {p.history_status === "established" ? <Badge tone="normal">Established baseline</Badge> : <Badge tone="neutral">Insufficient history</Badge>}
              {susp.length ? <Badge tone="suspicious">{susp.length} suspicious event{susp.length === 1 ? "" : "s"}</Badge> : null}
            </div>
            <div className="t-caption c-secondary" style={{ marginTop: 4 }}>Pseudonymised identifier · first seen {fmtDate(p.first_seen)} · last seen {fmtDate(p.last_seen)}</div>
          </div>
          {[["Total logins", fmtInt(p.total_logins)], ["Failed", `${fmtInt(p.failed_logins)} · ${fmtRate(p.failure_rate, 1)}`], ["Logins / day", p.avg_logins_per_day.toFixed(1)],
            ["Typical gap", p.median_hours_between_logins !== null ? `${p.median_hours_between_logins.toFixed(1)} h` : "—"]].map(([k, v]) => (
            <div key={k} style={{ minWidth: 72 }}>
              <div className="t-caption c-secondary">{k}</div>
              <div className="t-card-title tabular">{v}</div>
            </div>
          ))}
          <Button icon={<Download size={16} />} onClick={() => saveBlob(new Blob([JSON.stringify(p, null, 2)], { type: "application/json" }), `user_baseline_${p.user_token}.json`)}>Export profile</Button>
        </div>
      </Card>

      <div className="row row-2-1">
        <HoursCard p={p} flaggedHours={flaggedHours} />
        <Card>
          <CardHeader title="Common login days" subtitle="Weekday distribution of past logins" />
          <DaysBars dist={p.day_distribution} common={p.common_days} />
        </Card>
      </div>

      <div className="row" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))" }}>
        <KnownCard title="Known devices" icon={Monitor} known={p.known_devices} fresh={newValues("device", p.known_devices)} subtitle={`${Object.keys(p.known_devices).length} devices in baseline`} />
        <KnownCard title="Known browsers" icon={Globe} known={p.known_browsers} fresh={newValues("browser", p.known_browsers)} subtitle={`${Object.keys(p.known_browsers).length} browsers in baseline`} />
        <KnownCard title="Known locations" icon={MapPin} known={p.known_locations} fresh={newValues("location", p.known_locations)}
          subtitle={`Countries / cities in baseline · ${p.distinct_ips} IPs${p.distinct_networks ? ` (${p.distinct_networks} networks)` : ""}`} />
      </div>

      <div className="row row-2-1">
        <Card>
          <CardHeader title="Recent logins for this user" subtitle={runId ? `Run #${runId} · scored with the active model · newest first` : "No detection run yet"}
            action={runId ? <Link className="btn btn-secondary" href={`/detections/?run=${runId}&user=${encodeURIComponent(token)}`}>Open in detections</Link> : undefined} />
          {recent.error ? <ErrorState error={recent.error} onRetry={recent.reload} />
            : !runId ? <EmptyState title="Run detection to see scored logins" />
            : !recent.data ? <LoadingCard lines={4} />
            : recent.data.items.length === 0 ? <EmptyState title="No logins for this user in the latest run" />
            : <div className="list" style={{ gap: 0 }}>{recent.data.items.map((r) => <RecentRow key={r.record_id} r={r} runId={runId} />)}</div>}
        </Card>
        <Card>
          <CardHeader title="New users" subtitle="How insufficient history is handled (FR-04)" />
          <HintBox text="Until a user has the minimum number of prior logins (5 by default), baseline features (new IP, new device, rare hour…) are neutralised and events are tagged “Insufficient history”." />
          {[[true, "Not flagged just for being new"], [true, "Failed-login bursts still detected"], [true, "Login-frequency spikes still detected"], [false, "No personal habit comparison yet"]].map(([ok, t]) => (
            <div key={t as string} className="hstack-8 t-small">
              {ok ? <CircleCheck size={16} color="var(--status-normal)" aria-hidden /> : <CircleX size={16} color="var(--text-muted)" aria-hidden />}{t as string}
            </div>
          ))}
          <div className="form-group" style={{ gap: 6 }}>
            <span><Badge tone="neutral">Insufficient history</Badge></span>
            <span className="t-caption c-secondary">{dash.data ? `${fmtInt(dash.data.overview.insufficient_history_records)} records in run #${runId}` : "—"}</span>
          </div>
        </Card>
      </div>
    </>
  );
}

function HintBox({ text }: { text: string }) {
  return <div className="notice" style={{ background: "var(--bg-subtle)", color: "var(--text-primary)" }}><Info size={16} aria-hidden /><span>{text}</span></div>;
}

function HoursCard({ p, flaggedHours }: { p: UserProfile; flaggedHours: Set<number> }) {
  const max = Math.max(1, ...p.hour_distribution);
  const typical = new Set(p.typical_hours);
  const w = p.usual_hour_window;
  return (
    <Card>
      <CardHeader title="Typical login hours" subtitle={`Past logins by hour (UTC)${w ? ` · usual window ${hourLabel(w[0])}–${hourLabel(w[1] + 1)}` : ""}`} />
      <Legend items={[{ label: "Typical hours", color: "var(--brand-primary)" }, { label: "Other hours", color: "var(--chart-normal)" }, { label: "Hour of a flagged login", color: "var(--status-suspicious)" }]} />
      <div className="hourstrip" style={{ height: 150 }} role="img" aria-label={`Typical login hours: ${p.typical_hours.map(hourLabel).join(", ")}`}>
        {p.hour_distribution.map((v, h) => (
          <div key={h} className={`bar${flaggedHours.has(h) ? " flag" : typical.has(h) ? " typical" : ""}`}
            style={{ height: `${Math.max(flaggedHours.has(h) ? 10 : 1.5, (v / max) * 100)}%` }} title={`${hourLabel(h)}: ${v} logins`} />
        ))}
      </div>
      <div className="hourstrip">
        {Array.from({ length: 24 }, (_, h) => <span key={h} className="t-caption c-muted" style={{ textAlign: "center", fontSize: 11 }}>{h % 3 === 0 ? `${String(h).padStart(2, "0")}h` : ""}</span>)}
      </div>
    </Card>
  );
}

function DaysBars({ dist, common }: { dist: Record<string, number>; common: string[] }) {
  const max = Math.max(1, ...Object.values(dist));
  return (
    <div className="form-group">
      {Object.entries(dist).map(([d, v]) => (
        <div key={d} className="hstack">
          <span className="t-caption c-secondary" style={{ width: 32 }}>{d}</span>
          <div className="progress grow"><div className="progress-fill" style={{ width: `${(v / max) * 100}%`, background: common.includes(d) ? "var(--brand-primary)" : "var(--chart-normal)" }} /></div>
          <span className="t-mono" style={{ width: 32, textAlign: "right" }}>{v}</span>
        </div>
      ))}
    </div>
  );
}

function KnownCard({ title, subtitle, icon: Icon, known, fresh }: { title: string; subtitle: string; icon: typeof Monitor; known: Record<string, number>; fresh: string[] }) {
  const entries = Object.entries(known).sort((a, b) => b[1] - a[1]);
  return (
    <Card>
      <CardHeader title={title} subtitle={subtitle} />
      <div className="list" style={{ gap: 8 }}>
        {entries.slice(0, 4).map(([k, v]) => (
          <div key={k} className="list-row" style={{ background: "var(--bg-subtle)", border: 0 }}>
            <Icon size={16} color="var(--text-secondary)" aria-hidden />
            <span className="t-small-strong grow ellipsis">{loc(k)}</span>
            <span className="t-caption c-secondary">{fmtInt(v)} login{v === 1 ? "" : "s"}</span>
          </div>
        ))}
        {entries.length > 4 ? <span className="t-caption c-muted">+ {entries.length - 4} more</span> : null}
        {fresh.slice(0, 3).map((k) => (
          <div key={`new-${k}`} className="list-row" style={{ background: "var(--status-suspicious-tint)", border: 0 }}>
            <Icon size={16} color="var(--status-suspicious)" aria-hidden />
            <span className="t-small-strong grow ellipsis">{loc(k)}</span>
            <Badge tone="suspicious">New</Badge>
          </div>
        ))}
      </div>
    </Card>
  );
}

function RecentRow({ r, runId }: { r: ResultRecord; runId: number }) {
  const s = r.classification === "suspicious";
  return (
    <Link href={`/detections/?run=${runId}&record=${r.record_id}`} className="hstack" style={{ padding: "14px 0", borderBottom: "1px solid var(--border-default)", alignItems: "flex-start" }}>
      <span style={{ width: 8, height: 8, borderRadius: 4, marginTop: 6, background: s ? "var(--status-suspicious)" : "var(--status-normal)", flexShrink: 0 }} aria-hidden />
      <span className="t-small c-secondary nowrap" style={{ width: 96 }}>{fmtDateTime(r.timestamp)}</span>
      <div className="grow">
        <div className="t-small-strong">{[loc(r.location), r.device, r.browser].filter(Boolean).join(" · ")}</div>
        <div className={`t-caption ${s ? "c-danger" : "c-muted"}`}>{r.reasons.length ? r.reasons.slice(0, 3).join(" · ") : "matches baseline"}</div>
      </div>
      <span className={`t-mono-strong${s ? " c-danger" : ""}`}>{fmtScore(r.final_anomaly_score)}</span>
      <StatusBadge classification={r.classification} history={r.history_status} />
    </Link>
  );
}
