"use client";

import { Suspense, useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { Activity, Download, FileText } from "lucide-react";
import { api, downloadFile, fetchBlobUrl } from "@/lib/api";
import { useAsync } from "@/lib/hooks";
import { fmtInt, fmtRate, fmtScore } from "@/lib/format";
import type { ModelMetadata } from "@/lib/types";
import { usePageHeader } from "@/components/layout/PageHeader";
import { Card, CardHeader } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { Badge } from "@/components/ui/Badge";
import { SelectField } from "@/components/ui/Field";
import { MODEL_COLORS } from "@/components/ui/Legend";
import { Modal } from "@/components/ui/Modal";
import { Notice } from "@/components/ui/Notice";
import { EmptyState, ErrorState, LoadingCard } from "@/components/ui/States";
import { useToast } from "@/components/ui/Toast";

type KVRow = [string, string, boolean?];

export default function ReportsPage() {
  return <Suspense><Reports /></Suspense>;
}

function Reports() {
  usePageHeader("Machine learning", "Reports");
  const params = useSearchParams();
  const router = useRouter();
  const toast = useToast();
  const models = useAsync(() => api.models(), []);
  const runs = useAsync(() => api.runs(), []);
  const [versionChoice, setVersion] = useState<string | null>(params.get("version"));
  const version = versionChoice ?? (models.data?.length ? (models.data.find((m) => m.is_active) ?? models.data[0]).version : null);
  const [preview, setPreview] = useState<{ name: string; url: string } | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview.url); }, [preview]);
  const detail = useAsync(() => api.model(version as string), [version], !!version);
  const charts = useAsync(() => api.modelCharts(version as string), [version], !!version);
  const md = detail.data?.metadata;

  const run = async (key: string, fn: () => Promise<void>) => {
    setBusy(key);
    try { await fn(); } catch (e) { toast.error(e); } finally { setBusy(null); }
  };

  return (
    <div className="row row-2-1">
      <Card>
        <CardHeader title="Model evaluation report" subtitle="Generated after training · same content as report.md"
          action={version ? <Button icon={<Download size={16} />} loading={busy === "md"} onClick={() => run("md", () => downloadFile(`/api/models/${encodeURIComponent(version)}/report`, `report_${version}.md`))}>Download report</Button> : undefined} />
        {models.error ? <ErrorState error={models.error} onRetry={models.reload} />
          : models.data && models.data.length === 0 ? <EmptyState icon={<FileText size={20} />} title="No reports yet" text="A report with metrics and charts is written every time a model is trained." />
          : (
            <>
              <SelectField label="Model version" value={version ?? ""} onChange={(e) => { setVersion(e.target.value); router.replace(`/reports/?version=${encodeURIComponent(e.target.value)}`); }}
                options={(models.data ?? []).map((m) => ({ value: m.version, label: `${m.version}${m.is_active ? " · active" : ""}` }))} />
              {detail.error ? <ErrorState error={detail.error} onRetry={detail.reload} /> : !md ? <LoadingCard lines={8} /> : <ReportBody md={md} />}
              {md ? (
                <Section title="Charts">
                  {charts.error ? <ErrorState error={charts.error} onRetry={charts.reload} />
                    : !charts.data ? <LoadingCard lines={2} />
                    : charts.data.charts.length === 0 ? <span className="t-caption c-secondary">No charts were written for this model.</span> : (
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(240px, 1fr))", gap: 12 }}>
                    {charts.data.charts.map((f) => (
                      <div key={f} className="list-row">
                        <FileText size={16} color="var(--brand-primary)" aria-hidden />
                        <button type="button" className="btn-link grow" style={{ textAlign: "left", fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--text-primary)" }}
                          onClick={() => run(`p-${f}`, async () => setPreview({ name: f, url: await fetchBlobUrl(`/api/models/${encodeURIComponent(md.version)}/report/${f}`) }))}>
                          {f}
                        </button>
                        <button type="button" className="icon-btn" style={{ width: 28, height: 28, border: 0 }} aria-label={`Download ${f}`}
                          onClick={() => run(`d-${f}`, () => downloadFile(`/api/models/${encodeURIComponent(md.version)}/report/${f}`, `${md.version}_${f}`))}><Download size={16} /></button>
                      </div>
                    ))}
                  </div>
                  )}
                </Section>
              ) : null}
            </>
          )}
      </Card>

      <Card>
        <CardHeader title="Suspicious login reports" subtitle="CSV exports per detection run" />
        {runs.error ? <ErrorState error={runs.error} onRetry={runs.reload} />
          : !runs.data ? <LoadingCard lines={4} />
          : runs.data.length === 0 ? <EmptyState title="No detection runs yet" />
          : runs.data.slice(0, 6).map((r) => (
            <div key={r.id} className="list-row" style={{ flexDirection: "column", alignItems: "stretch", gap: 10 }}>
              <div className="hstack-8">
                <Activity size={16} color="var(--text-secondary)" aria-hidden />
                <span className="t-small-strong grow ellipsis">Run #{r.id} · {r.dataset_name ?? `dataset ${r.dataset_id}`}</span>
                {r.kind === "detection" ? <Badge tone="info">Detection</Badge> : <Badge tone="neutral">Training</Badge>}
              </div>
              <span className="t-caption c-secondary">{fmtInt(r.n_records)} records · {fmtInt(r.n_suspicious)} suspicious</span>
              <Button variant="primary" block icon={<Download size={16} />} loading={busy === `s-${r.id}`} onClick={() => run(`s-${r.id}`, () => api.exportCsv(r.id, "suspicious"))}>Suspicious logins (CSV)</Button>
              <Button block icon={<Download size={16} />} loading={busy === `a-${r.id}`} onClick={() => run(`a-${r.id}`, () => api.exportCsv(r.id))}>All scored logins (CSV)</Button>
            </div>
          ))}
        <Notice>Exports contain pseudonymised user tokens and masked IPs only. Raw identifiers never leave the server.</Notice>
      </Card>

      {preview ? (
        <Modal title={preview.name} subtitle={version ?? undefined} width={920} onClose={() => { URL.revokeObjectURL(preview.url); setPreview(null); }}>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={preview.url} alt={`${preview.name} chart`} style={{ width: "100%", height: "auto", borderRadius: 10, border: "1px solid var(--border-default)" }} />
        </Modal>
      ) : null}
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return <div className="form-group"><span className="t-overline c-muted">{title}</span>{children}</div>;
}

function KV({ rows }: { rows: Array<[string, string, boolean?]> }) {
  return (
    <div>
      {rows.map(([k, v, mono]) => (
        <div key={k} className="hstack" style={{ padding: "8px 0", borderBottom: "1px solid var(--border-default)", alignItems: "flex-start" }}>
          <span className="t-small c-secondary" style={{ width: 200, flexShrink: 0 }}>{k}</span>
          <span className={mono ? "t-mono" : "t-small-strong"} style={{ overflowWrap: "anywhere" }}>{v}</span>
        </div>
      ))}
    </div>
  );
}

function ReportBody({ md }: { md: ModelMetadata }) {
  const ae = md.autoencoder;
  const rows = md.comparison_test.filter((r) => r.key in MODEL_COLORS);
  const best = Math.max(0, ...rows.map((r) => r.f1));
  return (
    <>
      <Section title="Training data">
        <KV rows={[
          ["Dataset", `#${md.dataset_id ?? "—"} · ${fmtInt(md.n_records)} records · ${fmtInt(md.n_users)} users`],
          [`Split (${md.split.strategy})`, `train ${fmtInt(md.split.counts.train)} · validation ${fmtInt(md.split.counts.validation)} · test ${fmtInt(md.split.counts.test)}`],
          ["Context features", `${md.features.numeric.length} numeric + ${md.features.categorical.length} categorical → ${md.features.model_inputs.length} model inputs`],
          ["Attributes used", md.attributes_used.join(", ")],
        ]} />
      </Section>
      <Section title="Models">
        <KV rows={[
          ...(md.isolation_forest ? [["Isolation Forest", `${String(md.isolation_forest.n_estimators ?? "")} trees · contamination ${String(md.isolation_forest.contamination ?? "auto")}`, true] as KVRow] : []),
          ...(ae ? [["Autoencoder", `${ae.architecture.replace(/->/g, "→")} · ${ae.error_weighting ?? "uniform"} error · ${ae.epochs_run} epochs`, true] as KVRow] : []),
          (md.models ?? "hybrid") === "hybrid"
            ? ["Hybrid fusion", `final = ${md.fusion.alpha.toFixed(2)} × IF + ${md.fusion.beta.toFixed(2)} × AE · ${md.fusion.normalization?.isolation_forest?.method ?? ""} · τ ${fmtScore(md.fusion.threshold)}`, true] as KVRow
            : ["Threshold", `${md.models === "isolation_forest" ? "Isolation Forest" : "Autoencoder"} only · final = its normalised score · τ ${fmtScore(md.fusion.threshold)}`, true] as KVRow,
        ]} />
      </Section>
      <Section title="Results · test split">
        {rows.length === 0 ? <span className="t-small c-secondary">No labels in the training dataset: only the suspicious share ({fmtRate(md.prediction_summary.suspicious_pct / 100)}) is reported.</span> : (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Model</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">F1-score</th><th className="num">FPR</th></tr></thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.key} className={r.key === "hybrid" && r.f1 >= best ? "best" : undefined}>
                    <td><span className="legend-item" style={{ color: "inherit" }}><span className="swatch" style={{ background: MODEL_COLORS[r.key] }} />{r.model}</span></td>
                    <td className="num mono-strong">{fmtScore(r.precision)}</td>
                    <td className="num mono-strong">{fmtScore(r.recall)}</td>
                    <td className="num mono-strong">{fmtScore(r.f1)}</td>
                    <td className="num mono-strong">{fmtRate(r.false_positive_rate)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Section>
    </>
  );
}
