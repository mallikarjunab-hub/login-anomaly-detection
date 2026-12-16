"use client";

import { useRef, useState, type DragEvent } from "react";
import { Activity, ChevronRight, CircleCheck, CircleX, Download, FileText, Info, Trash2, TriangleAlert, Upload } from "lucide-react";
import { api, ApiError, saveBlob, validationReportFrom } from "@/lib/api";
import { refreshSummary, useAsync, useServerLimits } from "@/lib/hooks";
import { ATTRIBUTE_LABELS, fmtInt, fmtRange } from "@/lib/format";
import type { Dataset, ValidationReport } from "@/lib/types";
import { usePageHeader } from "@/components/layout/PageHeader";
import { Card, CardHeader } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { Badge } from "@/components/ui/Badge";
import { TextField } from "@/components/ui/Field";
import { EmptyState, ErrorState, LoadingCard } from "@/components/ui/States";
import { useToast } from "@/components/ui/Toast";
import { SampleDataModal } from "@/components/features/SampleDataModal";
import { ConfirmModal } from "@/components/features/ConfirmModal";


const EXPECTED: Array<{ attr: string; accepted: string; need: "Required" | "Optional" | "Evaluation" }> = [
  { attr: "User ID", accepted: "user_id, username, account", need: "Required" },
  { attr: "Login timestamp", accepted: "timestamp, login_time, epoch s/ms", need: "Required" },
  { attr: "IP address", accepted: "ip, source_ip, client_ip", need: "Optional" },
  { attr: "Geographic location", accepted: "location or country + region + city", need: "Optional" },
  { attr: "Device information", accepted: "device, os, platform", need: "Optional" },
  { attr: "Browser information", accepted: "browser, user_agent", need: "Optional" },
  { attr: "Login status", accepted: "success/failed, true/false, 1/0", need: "Optional" },
  { attr: "Session information", accepted: "session_id, session_duration", need: "Optional" },
  { attr: "Ground-truth label", accepted: "is_anomaly, label, is_attack", need: "Evaluation" },
];

interface Rejected { filename: string; report: ValidationReport | null; message: string }

export default function DatasetsPage() {
  usePageHeader("Machine learning", "Datasets");
  const toast = useToast();
  const datasets = useAsync(() => api.datasets(), []);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const limits = useServerLimits();  // the server's upload limit (LAD_MAX_UPLOAD_MB), not a copy of it
  // The name follows the chosen file until the user types their own; then a new file keeps the typed name.
  const [nameEdited, setNameEdited] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [drag, setDrag] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);
  const [selected, setSelected] = useState<{ ds: Dataset; report: ValidationReport } | null>(null);
  const [rejected, setRejected] = useState<Rejected | null>(null);
  const [sampleOpen, setSampleOpen] = useState(false);
  const [toDelete, setToDelete] = useState<Dataset | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const pick = (f: File | undefined | null) => {
    setFileError(null);
    if (!f) return;
    if (!/\.csv$/i.test(f.name)) { setFileError("Only .csv files are accepted."); return; }
    if (limits && f.size > limits.max_upload_mb * 1024 * 1024) { setFileError(`File is larger than ${limits.max_upload_mb} MB.`); return; }
    setFile(f);
    setProgress(null);
    if (!nameEdited) setName(f.name.replace(/\.csv$/i, ""));
  };
  const onDrop = (e: DragEvent) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files?.[0]); };

  const showDataset = async (id: number) => {
    try {
      const ds = await api.dataset(id);
      if (ds.validation_report) setSelected({ ds, report: ds.validation_report });
    } catch (e) { toast.error(e); }
  };

  const upload = async () => {
    if (!file) return;
    setProgress(0);
    try {
      const res = await api.uploadDataset(file, name.trim() || undefined, setProgress);
      setProgress(1);
      toast.success(res.message);
      setRejected(null);
      if (res.dataset.validation_report) setSelected({ ds: res.dataset, report: res.dataset.validation_report });
      datasets.reload();
      refreshSummary();
      setFile(null); setName(""); setNameEdited(false);
    } catch (e) {
      setProgress(null);
      const report = validationReportFrom(e);
      setRejected({ filename: file.name, report, message: e instanceof ApiError ? e.message : "Upload failed." });
      setSelected(null);  // do not leave the previous file's report on screen next to this rejection
      toast.error(report?.errors?.[0] ?? e);
    }
  };

  return (
    <>
      <div className="row row-1-1">
        <Card>
          <CardHeader title="Upload login dataset" subtitle="CSV with historical login activity · validated before storage" />
          <div className={`dropzone${drag ? " drag" : ""}`} role="button" tabIndex={0}
            onClick={() => inputRef.current?.click()} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") inputRef.current?.click(); }}
            onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={onDrop}>
            <span className="icon-tile tone-brand" aria-hidden><Upload size={20} /></span>
            <span className="t-small-strong">Drop a CSV file here or <span className="c-brand">browse</span></span>
            <span className="t-caption c-muted">.csv only{limits ? ` · max ${limits.max_upload_mb} MB` : ""} · header row required · raw file is never stored</span>
            <input ref={inputRef} type="file" accept=".csv,text/csv" hidden onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} />
          </div>
          {fileError ? <span className="field-error" role="alert">{fileError}</span> : null}
          {file ? (
            <div className="list-row">
              <FileText size={18} color="var(--brand-primary)" aria-hidden />
              <div className="grow form-group" style={{ gap: 6 }}>
                <div className="hstack">
                  <span className="t-small-strong grow ellipsis">{file.name}</span>
                  <span className="t-caption c-success">{(file.size / 1024).toFixed(0)} KB{progress === 1 ? " · validated" : progress !== null ? ` · ${Math.round(progress * 100)}%` : " · ready"}</span>
                </div>
                <div className="progress"><div className="progress-fill" style={{ width: `${(progress ?? 0) * 100}%`, background: "var(--status-normal)" }} /></div>
              </div>
            </div>
          ) : null}
          <div className="hstack" style={{ alignItems: "flex-end" }}>
            <div className="grow"><TextField label="Dataset name" value={name} maxLength={120} placeholder="April 2026 logins" onChange={(e) => { setName(e.target.value); setNameEdited(e.target.value.trim() !== ""); }} /></div>
            <Button variant="primary" icon={<Upload size={16} />} disabled={!file} loading={progress !== null && progress < 1} onClick={upload}>Upload &amp; validate</Button>
          </div>
          <div className="list-row" style={{ background: "var(--bg-subtle)" }}>
            <Activity size={16} color="var(--text-secondary)" aria-hidden />
            <span className="t-caption c-secondary grow">No data yet? Generate a labelled synthetic dataset (6 attack scenarios).</span>
            <button type="button" className="btn-link" onClick={() => setSampleOpen(true)}>Generate</button>
          </div>
        </Card>

        <Card>
          <CardHeader title="Expected attributes" subtitle="Column names are matched flexibly (case, spaces and aliases ignored)" />
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Attribute</th><th>Accepted columns / values</th><th>Need</th></tr></thead>
              <tbody>
                {EXPECTED.map((x) => (
                  <tr key={x.attr}>
                    <td className="t-small-strong">{x.attr}</td>
                    <td className="t-caption c-secondary" style={{ whiteSpace: "normal" }}>{x.accepted}</td>
                    <td><Badge tone={x.need === "Required" ? "suspicious" : x.need === "Evaluation" ? "info" : "neutral"}>{x.need}</Badge></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      {selected ? <ValidationCard ds={selected.ds} report={selected.report} /> : null}

      <div className="row row-2-1">
        <Card>
          <CardHeader title="Stored datasets" subtitle="Pseudonymised records in SQLite · delete removes records and runs" />
          {datasets.error ? <ErrorState error={datasets.error} onRetry={datasets.reload} />
            : !datasets.data ? <LoadingCard lines={3} />
            : datasets.data.length === 0 ? <EmptyState title="No datasets yet" text="Upload a CSV or generate a synthetic dataset to get started." />
            : (
              <div className="table-wrap">
                <table className="table">
                  <thead><tr><th>#</th><th>Name</th><th className="num">Records</th><th className="num">Users</th><th>Period</th><th>Labels</th><th><span className="sr-only">Actions</span></th></tr></thead>
                  <tbody>
                    {datasets.data.map((d) => (
                      <tr key={d.id} className={`clickable${selected?.ds.id === d.id ? " selected" : ""}`} tabIndex={0}
                        onClick={() => showDataset(d.id)} onKeyDown={(e) => { if (e.key === "Enter") showDataset(d.id); }}>
                        <td className="c-secondary">{d.id}</td>
                        <td className="t-small-strong ellipsis" style={{ maxWidth: 200 }}>{d.name}</td>
                        <td className="num mono">{fmtInt(d.n_rows)}</td>
                        <td className="num mono">{fmtInt(d.n_users)}</td>
                        <td className="c-secondary">{fmtRange(d.time_start, d.time_end)}</td>
                        <td>{d.has_labels ? <Badge tone="info">Labelled</Badge> : <Badge tone="neutral">Unlabelled</Badge>}</td>
                        <td className="num">
                          <span className="hstack-8" style={{ justifyContent: "flex-end" }}>
                            <button type="button" className="icon-btn" style={{ width: 28, height: 28, border: 0 }} aria-label={`Delete dataset ${d.name}`}
                              onClick={(e) => { e.stopPropagation(); setToDelete(d); }}><Trash2 size={16} /></button>
                            <ChevronRight size={16} color="var(--text-muted)" aria-hidden />
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
        </Card>
        <Card>
          <CardHeader title="Rejected upload" subtitle="Last file that failed validation (HTTP 422)" />
          {rejected ? (
            <>
              <div className="list-row" style={{ borderColor: "var(--status-suspicious)" }}>
                <FileText size={16} color="var(--status-suspicious)" aria-hidden />
                <span className="t-small-strong grow ellipsis">{rejected.filename}</span>
                <Badge tone="suspicious">Rejected</Badge>
              </div>
              <div className="notice notice-danger" style={{ flexDirection: "column", gap: 6 }}>
                {(rejected.report?.errors?.length ? rejected.report.errors : [rejected.message]).map((e) => <span key={e}>{e}</span>)}
                {rejected.report?.unused_columns?.length ? (
                  <span className="c-secondary" style={{ fontWeight: 400 }}>Found columns: {rejected.report.unused_columns.join(", ")}. Rename the columns and upload again.</span>
                ) : null}
              </div>
            </>
          ) : <EmptyState icon={<CircleCheck size={20} />} title="No rejected uploads" text="Files that fail validation are listed here with the reason. Nothing is stored for them." />}
        </Card>
      </div>

      {sampleOpen ? <SampleDataModal onClose={() => setSampleOpen(false)} onDone={(d) => { setSampleOpen(false); datasets.reload(); showDataset(d.id); }} /> : null}
      {toDelete ? (
        <ConfirmModal title="Delete dataset?" confirmLabel="Delete dataset"
          text={`“${toDelete.name}” and its ${fmtInt(toDelete.n_rows)} records will be removed, together with its detection runs. Trained models are kept.`}
          onClose={() => setToDelete(null)}
          onConfirm={async () => {
            try {
              await api.deleteDataset(toDelete.id);
              toast.success(`Dataset “${toDelete.name}” deleted.`);
              if (selected?.ds.id === toDelete.id) setSelected(null);
              datasets.reload(); refreshSummary();
            } catch (e) { toast.error(e); throw e; }
          }} />
      ) : null}
    </>
  );
}

function ValidationCard({ ds, report }: { ds: Dataset; report: ValidationReport }) {
  const dropped = report.rows_raw - report.rows_valid - report.duplicates_removed;
  const abnormal = report.label_counts?.abnormal ?? report.label_counts?.["1"] ?? null;
  const tiles: Array<[string, string, string?]> = [
    ["Status", report.status === "valid" ? "Valid" : "Invalid", report.status === "valid" ? "c-success" : "c-danger"],
    ["Rows read", fmtInt(report.rows_raw)],
    ["Valid rows stored", fmtInt(report.rows_valid)],
    ["Rows dropped", fmtInt(Math.max(0, dropped)), dropped > 0 ? "c-danger" : undefined],
    ["Duplicates removed", fmtInt(report.duplicates_removed), report.duplicates_removed > 0 ? "c-warning" : undefined],
    ["Users", fmtInt(report.n_users)],
    ["Labelled abnormal", report.has_labels ? fmtInt(abnormal ?? 0) : "—", "c-brand"],
  ];
  // When location was combined from country/region/city, show one combined row instead of the parts.
  const combined = (report.column_mapping.location ?? "").includes("+");
  const mapping = Object.entries(report.column_mapping)
    .filter(([canon]) => !(combined && ["country", "region", "city"].includes(canon)))
    .map(([canon, col]) => [canon, canon === "location" && combined ? col.split("+").join(" + ") : col] as const);
  const issues = [
    ...Object.entries(report.invalid_rows ?? {}).map(([k, b]) => ({ tone: "danger" as const, title: `${fmtInt(b.count)} rows dropped · ${k.replace(/_/g, " ")}`, text: b.message, rows: b.sample_rows })),
    ...(report.duplicates_removed ? [{ tone: "warning" as const, title: `${fmtInt(report.duplicates_removed)} duplicate records removed`, text: "Identical user, time, IP, device, browser and status", rows: [] as number[] }] : []),
    ...Object.entries(report.value_issues ?? {}).map(([k, b]) => ({ tone: "warning" as const, title: `${fmtInt(b.count)} ${k.replace(/_/g, " ")}`, text: b.message, rows: b.sample_rows })),
    ...report.warnings.map((w) => ({ tone: "warning" as const, title: w, text: "", rows: [] as number[] })),
  ];
  return (
    <Card>
      <CardHeader title={`Validation report · ${ds.original_filename ?? ds.name}`}
        subtitle={report.status === "valid" ? "Dataset accepted · invalid rows were dropped and are listed below with source row numbers" : "Dataset rejected"}
        action={<Button icon={<Download size={16} />} onClick={() => saveBlob(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }), `validation_report_dataset_${ds.id}.json`)}>Download report</Button>} />
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))", gap: 12 }}>
        {tiles.map(([k, v, cls]) => (
          <div key={k} className="metric">
            <span className="t-caption c-secondary">{k}</span>
            <span className={`t-card-title tabular ${cls ?? ""}`}>{v}</span>
          </div>
        ))}
      </div>
      <div className="row row-1-1">
        <div className="form-group">
          <span className="t-overline c-muted">Column mapping</span>
          <div className="table-wrap">
          <table className="table">
            <thead><tr><th>CSV column</th><th>Mapped to</th><th><span className="sr-only">State</span></th></tr></thead>
            <tbody>
              {mapping.map(([canon, col]) => (
                <tr key={canon}>
                  <td className="mono">{col}</td>
                  <td>{canon === "label" ? "Label (evaluation only)" : canon === "location" && combined ? "Location (combined)" : canon === "ip_address" ? "IP (pseudonymised)" : ATTRIBUTE_LABELS[canon] ?? canon}</td>
                  <td className="num"><CircleCheck size={16} color="var(--status-normal)" aria-label="mapped" /></td>
                </tr>
              ))}
              {report.unused_columns.map((col) => (
                <tr key={`u-${col}`}>
                  <td className="mono">{col}</td>
                  <td className="c-secondary">Not used (ignored)</td>
                  <td className="num"><Info size={16} color="var(--text-muted)" aria-label="ignored" /></td>
                </tr>
              ))}
            </tbody>
          </table>
          </div>
          {report.missing_optional_attributes.length ? (
            <span className="t-caption c-secondary">Missing optional attributes: {report.missing_optional_attributes.map((a) => ATTRIBUTE_LABELS[a] ?? a).join(", ")} — their features are skipped.</span>
          ) : null}
        </div>
        <div className="form-group">
          <span className="t-overline c-muted">Issues found</span>
          {issues.length === 0 ? <div className="notice notice-success"><CircleCheck size={16} />No issues: every row was valid.</div> : issues.map((i) => (
            <div key={i.title} className={`notice notice-${i.tone}`}>
              {i.tone === "danger" ? <CircleX size={16} aria-hidden /> : <TriangleAlert size={16} aria-hidden />}
              <div>
                <div className="t-small-strong c-primary">{i.title}</div>
                {i.text || i.rows.length ? (
                  <div className="t-caption c-secondary" style={{ fontWeight: 400 }}>{i.text}{i.rows.length ? ` · rows ${i.rows.slice(0, 6).join(", ")}${i.rows.length > 6 ? "…" : ""}` : ""}</div>
                ) : null}
              </div>
            </div>
          ))}
        </div>
      </div>
    </Card>
  );
}
