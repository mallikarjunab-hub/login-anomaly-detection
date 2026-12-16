"use client";

import { useMemo, useRef, useState } from "react";
import Link from "next/link";
import { CircleCheck, CircleX, Cpu, Download, LoaderCircle, Play, ScrollText, Trash2, Upload } from "lucide-react";
import { api, ApiError, saveBlob } from "@/lib/api";
import { refreshSummary, useAsync, useJob, useSummary } from "@/lib/hooks";
import { fmtDuration, fmtInt, fmtRange, fmtRate, fmtRelative, fmtScore, fmtSeconds } from "@/lib/format";
import type { ComparisonRow, Job, ModelEntry, ModelKind, ModelMetadata, TrainingConfig, TuningReport } from "@/lib/types";
import { usePageHeader } from "@/components/layout/PageHeader";
import { Card, CardHeader } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { Badge } from "@/components/ui/Badge";
import { SelectField, TextField } from "@/components/ui/Field";
import { Legend, MODEL_COLORS } from "@/components/ui/Legend";
import { Notice } from "@/components/ui/Notice";
import { EmptyState, ErrorState, LoadingCard } from "@/components/ui/States";
import { useToast } from "@/components/ui/Toast";
import { AlphaCurve } from "@/components/charts/AlphaCurve";
import { GroupedBars } from "@/components/charts/GroupedBars";
import { ConfirmModal } from "@/components/features/ConfirmModal";
import { Modal } from "@/components/ui/Modal";

const ARCHS: Record<string, { hidden: number[]; latent: number }> = {
  "32-16-6": { hidden: [32, 16], latent: 6 },
  "64-32-8": { hidden: [64, 32], latent: 8 },
  "16-8-4": { hidden: [16, 8], latent: 4 },
  "64-32-16-8": { hidden: [64, 32, 16], latent: 8 },
};
const KIND_LABEL: Record<ModelKind, string> = { hybrid: "Hybrid", isolation_forest: "Isolation Forest only", autoencoder: "Autoencoder only" };

/** Test-split F1 of the version's final classification (hybrid row, or its single detector), or null without labels. */
function finalF1(m: ModelEntry): number | null {
  const rows = m.summary?.comparison_test ?? [];
  const key = m.summary?.models && m.summary.models !== "hybrid" ? m.summary.models : "hybrid";
  return rows.find((r) => r.key === key)?.f1 ?? null;
}

function LogModal({ version, onClose }: { version: string; onClose: () => void }) {
  const log = useAsync(() => api.modelLog(version), [version]);
  return (
    <Modal title="Training log" subtitle={version} onClose={onClose} width={860}
      actions={<>
        <Button onClick={onClose}>Close</Button>
        <Button variant="primary" icon={<Download size={16} />} disabled={!log.data}
          onClick={() => { if (log.data) saveBlob(new Blob([log.data], { type: "text/plain" }), `${version}-training.log`); }}>Download log</Button>
      </>}>
      {log.error instanceof ApiError && log.error.status === 404
        ? <EmptyState icon={<ScrollText size={20} />} title="No training log for this model"
            text="It was trained before training logs were kept. Train it again to get a log with every stage, the autoencoder's epochs and the final metrics." />
        : log.error ? <ErrorState error={log.error} onRetry={log.reload} />
        : !log.data ? <span className="t-small c-secondary">Loading…</span>
        : <pre className="t-mono" tabIndex={0} aria-label={`Training log of ${version}`} style={{ maxHeight: 420, overflow: "auto", margin: 0, fontSize: 12, lineHeight: "18px", whiteSpace: "pre" }}>{log.data}</pre>}
    </Modal>
  );
}

function ImportButton({ onImported }: { onImported: (version: string, warnings: string[]) => void }) {
  const toast = useToast();
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const pick = async (file?: File) => {
    if (!file) return;
    setBusy(true);
    try {
      const res = await api.importModel(file);
      toast.success(`Model ${res.model.version} imported (inactive). Activate it to use it for detection.`);
      onImported(res.model.version, res.warnings);
    } catch (e) { toast.error(e); } finally { setBusy(false); }
  };
  return (
    <>
      <input ref={input} type="file" accept=".zip,application/zip" hidden aria-label="Model zip to import"
        onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} />
      <Button icon={<Upload size={16} />} loading={busy} onClick={() => input.current?.click()}
        title="Import a model zip exported from this application. Model files can run code when loaded: import only from people you trust.">
        Import model
      </Button>
    </>
  );
}

const archLabel = (k: string) => { const a = ARCHS[k]; return `d → ${[...a.hidden, a.latent, ...[...a.hidden].reverse()].join(" → ")} → d`; };
const archKey = (h: number[], l: number) => Object.keys(ARCHS).find((k) => ARCHS[k].latent === l && ARCHS[k].hidden.join() === h.join()) ?? "32-16-6";

export default function ModelsPage() {
  usePageHeader("Machine learning", "Models & evaluation");
  const toast = useToast();
  const models = useAsync(() => api.models(), []);
  const [versionChoice, setVersion] = useState<string | null>(null);
  const [startedJobId, setJobId] = useState<string | null>(null);
  const [toDelete, setToDelete] = useState<ModelEntry | null>(null);
  const [logVersion, setLogVersion] = useState<string | null>(null);
  const [importWarnings, setImportWarnings] = useState<string[]>([]);
  const lastJob = useAsync(() => api.jobs("training", 1), []);

  // Selected model: the user's pick while it still exists, else the active (or newest) model.
  const version = models.data?.some((m) => m.version === versionChoice) ? versionChoice
    : models.data?.length ? (models.data.find((m) => m.is_active) ?? models.data[0]).version : null;
  // Follow a job started here, or one that was already running when the page opened.
  const pending = lastJob.data?.[0];
  const jobId = startedJobId ?? (pending && (pending.status === "running" || pending.status === "queued") ? pending.id : null);

  const detail = useAsync(() => api.model(version as string), [version], !!version);
  const job = useJob(jobId, (j) => {
    refreshSummary();
    models.reload();
    if (j.status === "succeeded") {
      const v = (j.result as { version?: string } | null)?.version;
      toast.success(j.params?.activate === false
        ? `Model ${v ?? ""} trained. It is not active: activate it in the Model registry to use it for detection.`
        : `Model ${v ?? ""} trained and activated.`);
      if (v) setVersion(v);
    } else toast.error(j.error ?? "Training failed.");
  });
  const training = !!job && (job.status === "running" || job.status === "queued");
  const md = detail.data?.metadata;

  return (
    <>
      <div className="row row-1-1">
        <TrainForm busy={training} lastRun={md} onStarted={(j) => { setJobId(j.id); refreshSummary(); }} />
        <div className="stack">
          <RunCard job={job ?? lastJob.data?.[0] ?? null} md={md} live={training} />
          <FusionCard md={md} loading={detail.loading && !md} />
        </div>
      </div>

      {models.error ? <Card><ErrorState error={models.error} onRetry={models.reload} /></Card>
        : models.data && models.data.length === 0 ? (
          <Card><EmptyState icon={<Cpu size={20} />} title="No trained models yet" text="Choose a dataset above and train a model. Labelled datasets also produce precision, recall and F1 on the test split." /></Card>
        ) : (
          <>
            <div className="row row-2-1">
              <ComparisonCard md={md} version={version} />
              <Card>
                <CardHeader title="Precision · Recall · F1" subtitle="Test split · grouped by metric" />
                <Legend items={(md ? rowsOf(md) : []).map((r) => ({ label: r.key === "hybrid" ? "Hybrid" : r.model, color: MODEL_COLORS[r.key] }))} />
                {md?.comparison_test?.length ? (
                  <GroupedBars groups={["Precision", "Recall", "F1"]} series={rowsOf(md).map((r) => ({ key: r.key, label: r.model, color: MODEL_COLORS[r.key], values: [r.precision, r.recall, r.f1] }))} />
                ) : <EmptyState title="Needs labels" text="Train on a labelled dataset to compare models." />}
              </Card>
            </div>
            <div className="row row-2-1">
              <MatricesCard md={md} />
              <Card>
                <CardHeader title="Model registry" subtitle="Versioned bundles · one active model"
                  action={<ImportButton onImported={(v, warnings) => { setImportWarnings(warnings); models.reload(); setVersion(v); }} />} />
                {importWarnings.length ? (
                  <Notice tone="warning">
                    {importWarnings.map((w) => <div key={w}>{w}</div>)}
                    <button type="button" className="btn-link" onClick={() => setImportWarnings([])}>Dismiss</button>
                  </Notice>
                ) : null}
                <div className="list">
                  {(models.data ?? []).map((m) => (
                    // Clicking anywhere on the row is a mouse shortcut; keyboard and screen-reader users select with the
                    // version button, so the row itself is not a control wrapped around other controls.
                    <div key={m.version} className={`list-row${m.version === version ? " active" : ""}`}
                      style={{ cursor: "pointer" }} onClick={() => setVersion(m.version)}>
                      <Cpu size={18} color={m.version === version ? "var(--brand-primary)" : "var(--text-muted)"} aria-hidden />
                      <div className="grow" style={{ minWidth: 0 }}>
                        <div className="hstack" style={{ gap: 8 }}>
                          <button type="button" className="row-select t-mono-strong ellipsis grow" aria-pressed={m.version === version}
                            aria-label={`Show model ${m.version}`} onClick={(e) => { e.stopPropagation(); setVersion(m.version); }}>{m.version}</button>
                          {m.is_active ? <Badge tone="normal">Active</Badge> : (
                            <span className="hstack-8">
                              <button type="button" className="btn-link" onClick={async (e) => {
                                e.stopPropagation();
                                try { await api.activateModel(m.version); toast.success(`Model ${m.version} is now active.`); models.reload(); refreshSummary(); } catch (err) { toast.error(err); }
                              }}>Activate</button>
                              <button type="button" className="icon-btn" style={{ width: 28, height: 28, border: 0 }} aria-label={`Delete model ${m.version}`}
                                onClick={(e) => { e.stopPropagation(); setToDelete(m); }}><Trash2 size={16} /></button>
                            </span>
                          )}
                        </div>
                        <div className="hstack" style={{ gap: 8 }}>
                          <span className="t-caption c-secondary ellipsis grow">
                            {KIND_LABEL[m.summary?.models ?? "hybrid"]} · {m.summary?.imported ? "imported" : `dataset #${m.dataset_id ?? "—"}`} · {finalF1(m) !== null ? `F1 ${fmtScore(finalF1(m))}` : "no labels"}
                          </span>
                          <button type="button" className="icon-btn" style={{ width: 28, height: 28, border: 0 }} aria-label={`Training log of ${m.version}`}
                            title="Training log" onClick={(e) => { e.stopPropagation(); setLogVersion(m.version); }}><ScrollText size={16} /></button>
                          <button type="button" className="icon-btn" style={{ width: 28, height: 28, border: 0 }} aria-label={`Download model ${m.version}`}
                            title="Download model, report and training log (zip)"
                            onClick={async (e) => {
                              e.stopPropagation();
                              try { await api.exportModel(m.version); } catch (err) { toast.error(err); }
                            }}><Download size={16} /></button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </Card>
            </div>
          </>
        )}
      {logVersion ? <LogModal version={logVersion} onClose={() => setLogVersion(null)} /> : null}
      {toDelete ? (
        <ConfirmModal title="Delete model?" confirmLabel="Delete model" onClose={() => setToDelete(null)}
          text={`Model ${toDelete.version} and its report will be deleted. Detection runs made with it are kept.`}
          onConfirm={async () => {
            try { await api.deleteModel(toDelete.version); toast.success("Model deleted."); models.reload(); }
            catch (e) { toast.error(e); throw e; }
          }} />
      ) : null}
    </>
  );
}

const rowsOf = (md: ModelMetadata): ComparisonRow[] => md.comparison_test.filter((r) => r.key in MODEL_COLORS);

// ------------------------------------------------------------------ feature-signal presets (docs/DATASET_RBA.md)
const SIGNAL_GROUPS: Record<string, string[]> = { none: [], time: ["group:time"], failure: ["group:failure"], "time+failure": ["group:time", "group:failure"] };
const groupKey = (ex: string[]) => Object.keys(SIGNAL_GROUPS).find((k) => [...SIGNAL_GROUPS[k]].sort().join() === [...ex].sort().join()) ?? "custom";
/** configs/rba.json: for data where most users have few earlier logins. */
function applyThinHistory(c: TrainingConfig) {
  c.features.min_history = 1;
  c.features.population_features = true;
  c.features.exclude = [...SIGNAL_GROUPS["time+failure"]];
  c.features.include_categorical = false;
  c.fusion.alert_rate = 0.02;
}
function presetKey(c: TrainingConfig, d: TrainingConfig | null): string {
  const t = structuredClone(c); applyThinHistory(t);
  const same = (a: TrainingConfig, b: TrainingConfig) =>
    JSON.stringify([a.features, a.fusion.alert_rate ?? null]) === JSON.stringify([b.features, b.fusion.alert_rate ?? null]);
  if (same(c, t)) return "thin";
  return d && same(c, d) ? "default" : "custom";
}
const ALERT_RULES = [
  { value: "f1", label: "Best F1" }, { value: "f2", label: "Best F2 (recall)" }, { value: "youden", label: "Best Youden J" },
  ...[0.01, 0.02, 0.05].map((r) => ({ value: `rate:${r}`, label: `Top ${r * 100}% of logins` })),
];

// ------------------------------------------------------------------ training form (FR-05, FR-06)
function TrainForm({ busy, lastRun, onStarted }: { busy: boolean; lastRun?: ModelMetadata; onStarted: (j: Job) => void }) {
  const toast = useToast();
  const datasets = useAsync(() => api.datasets(), []);
  const defaults = useAsync(() => api.defaultConfig(), []);
  const [cfgEdit, setCfg] = useState<TrainingConfig | null>(null);
  const [datasetChoice, setDatasetId] = useState("");
  const [alphaMode, setAlphaMode] = useState("tune");
  const [submitting, setSubmitting] = useState(false);
  const [activateChoice, setActivate] = useState<boolean | null>(null);
  const cfg = cfgEdit ?? defaults.data ?? null;  // edits go through up(), which clones before changing
  const summary = useSummary();
  const preferred = summary?.active_model?.dataset_id;
  // Off by default once a model is active, so a test model never replaces the one detection relies on by accident.
  const hasActive = !!summary?.active_model;
  const activate = activateChoice ?? !hasActive;
  const pick = datasets.data?.find((d) => d.id === preferred) ?? datasets.data?.find((d) => d.has_labels) ?? datasets.data?.[0];
  const datasetId = datasetChoice || (pick ? String(pick.id) : "");
  const ds = datasets.data?.find((d) => String(d.id) === datasetId);

  if (!cfg) return defaults.error ? <Card><ErrorState error={defaults.error} onRetry={defaults.reload} /></Card> : <LoadingCard lines={10} />;
  const base = cfg;  // the defaults until the first edit
  const up = (fn: (c: TrainingConfig) => void) => setCfg((c) => { const n = structuredClone(c ?? base); fn(n); return n; });
  const num = (v: string) => (v.trim() === "" ? NaN : Number(v));
  const errs = {
    trees: !(cfg.isolation_forest.n_estimators >= 10 && cfg.isolation_forest.n_estimators <= 2000) ? "10 – 2,000" : null,
    epochs: !(cfg.autoencoder.epochs >= 1 && cfg.autoencoder.epochs <= 500) ? "1 – 500" : null,
    batch: !(cfg.autoencoder.batch_size >= 8 && cfg.autoencoder.batch_size <= 4096) ? "8 – 4,096" : null,
    lr: !(cfg.autoencoder.learning_rate > 0 && cfg.autoencoder.learning_rate <= 0.1) ? "0 – 0.1" : null,
    minh: !(cfg.features.min_history >= 1 && cfg.features.min_history <= 100) ? "1 – 100" : null,
    noise: !(cfg.autoencoder.noise_std >= 0 && cfg.autoencoder.noise_std <= 1) ? "0 – 1" : null,
  };
  const invalid = Object.values(errs).some(Boolean) || !datasetId;
  const t = cfg.tuning;
  const ifCandidates = t.if_n_estimators.length * t.if_max_samples.length * t.if_max_features.length;
  const aeCandidates = t.ae_architectures.length * t.ae_noise_std.length;
  const test = 1 - cfg.split.train - cfg.split.validation;
  const submit = async () => {
    setSubmitting(true);
    try {
      const c = structuredClone(cfg);
      c.fusion.alpha = alphaMode === "tune" || c.models !== "hybrid" ? null : Number(alphaMode);
      const { job } = await api.train(Number(datasetId), c, activate);
      toast.info("Training started in the background.");
      onStarted(job);
    } catch (e) { toast.error(e); } finally { setSubmitting(false); }
  };

  return (
    <Card>
      <CardHeader title="Train a new model" subtitle="All parameters are configurable and saved with the model version" />
      <div className="form-group">
        <span className="t-overline c-muted">What to train</span>
        <div className="fields fields-2">
          <SelectField label="Models to train" value={cfg.models} onChange={(e) => up((c) => { c.models = e.target.value as ModelKind; })}
            options={[{ value: "hybrid", label: "Hybrid (IF + AE)" }, { value: "isolation_forest", label: "Isolation Forest only" },
              { value: "autoencoder", label: "Autoencoder only" }]} />
        </div>
        <span className="t-caption c-secondary">
          {cfg.models === "hybrid" ? "Both detectors, combined by score fusion (the full framework)."
            : `${cfg.models === "isolation_forest" ? "Isolation Forest" : "Autoencoder"} on its own: evaluated, reported and usable for detection like the hybrid, so all three can be compared.`}
        </span>
      </div>

      <div className="form-group">
        <span className="t-overline c-muted">Data &amp; split</span>
        <div className="fields fields-2">
          <SelectField label="Training dataset" value={datasetId} onChange={(e) => setDatasetId(e.target.value)}
            options={(datasets.data ?? []).map((d) => ({ value: String(d.id), label: `#${d.id} · ${d.name} (${fmtInt(d.n_rows)})` }))} />
          <SelectField label="Split strategy" value={cfg.split.chronological ? "chrono" : "random"} onChange={(e) => up((c) => { c.split.chronological = e.target.value === "chrono"; })}
            options={[{ value: "chrono", label: "Chronological" }, { value: "random", label: "Random (stratified)" }]} />
          <SelectField label="Context features" value={cfg.features.extended_features ? "ext" : "basic"} onChange={(e) => up((c) => { c.features.extended_features = e.target.value === "ext"; })}
            hint="Extended adds network, IP-velocity and session features" options={[{ value: "ext", label: "Extended" }, { value: "basic", label: "Basic (v1)" }]} />
          <TextField label="Min. history per user" inputMode="numeric" value={String(cfg.features.min_history)} error={errs.minh}
            onChange={(e) => up((c) => { c.features.min_history = num(e.target.value); })} />
        </div>
        <div className="splitbar" aria-label={`Train ${Math.round(cfg.split.train * 100)}%, validation ${Math.round(cfg.split.validation * 100)}%, test ${Math.round(test * 100)}%`}>
          {[["Train", cfg.split.train, "var(--brand-primary)"], ["Validation", cfg.split.validation, "var(--model-ae)"], ["Test", test, "var(--model-hybrid)"]].map(([l, v, col]) => (
            <div key={l as string} style={{ flex: v as number }}>
              <div className="seg" style={{ background: col as string }} />
              <span className="t-caption-strong">{l as string} {Math.round((v as number) * 100)}%</span>
            </div>
          ))}
        </div>
        <span className="t-caption c-secondary">
          {ds ? `${ds.name}: ${fmtInt(ds.n_rows)} records · ${fmtRange(ds.time_start, ds.time_end)}. ` : ""}
          Preprocessing, both detectors and score normalisers are fitted on train only; α and thresholds are chosen on validation; all models are compared on test (no leakage).
        </span>
      </div>

      <div className="form-group">
        <span className="t-overline c-muted">Feature signals</span>
        <div className="fields fields-3">
          <SelectField label="Settings preset" value={presetKey(cfg, defaults.data ?? null)}
            onChange={(e) => up((c) => {
              const d = defaults.data;
              if (e.target.value === "thin") applyThinHistory(c);
              else if (e.target.value === "default" && d) { c.features = structuredClone(d.features); c.fusion.alert_rate = d.fusion.alert_rate ?? null; }
            })}
            options={[{ value: "default", label: "Project defaults" }, { value: "thin", label: "Thin user history" },
              ...(presetKey(cfg, defaults.data ?? null) === "custom" ? [{ value: "custom", label: "Custom" }] : [])]} />
          <SelectField label="Population features" value={cfg.features.population_features ? "on" : "off"}
            onChange={(e) => up((c) => { c.features.population_features = e.target.value === "on"; })}
            options={[{ value: "off", label: "Off" }, { value: "on", label: "On" }]} />
          <SelectField label="Ignore signal groups" value={groupKey(cfg.features.exclude)}
            onChange={(e) => up((c) => { if (e.target.value in SIGNAL_GROUPS) c.features.exclude = [...SIGNAL_GROUPS[e.target.value]]; })}
            options={[{ value: "none", label: "None" }, { value: "time", label: "Time of day" }, { value: "failure", label: "Failed logins" },
              { value: "time+failure", label: "Time + failures" }, ...(groupKey(cfg.features.exclude) === "custom" ? [{ value: "custom", label: "Custom" }] : [])]} />
        </div>
        <span className="t-caption c-secondary">
          &ldquo;Thin user history&rdquo; sets min. history 1, turns population features on (how rare the country and device are across all users), ignores time and failure signals and alerts on the top 2% of logins. Suggested when the upload warns that baselines are thin.
        </span>
      </div>

      <fieldset className="form-group" disabled={cfg.models === "autoencoder"}>
        <span className="t-overline c-muted">Isolation Forest</span>
        {cfg.models === "autoencoder" ? <span className="t-caption c-secondary">Not used: training the Autoencoder only.</span> : null}
        <div className="fields fields-3">
          <TextField label="Trees (n_estimators)" inputMode="numeric" value={String(cfg.isolation_forest.n_estimators)} error={errs.trees}
            onChange={(e) => up((c) => { c.isolation_forest.n_estimators = num(e.target.value); })} />
          <SelectField label="Contamination" value={String(cfg.isolation_forest.contamination)} onChange={(e) => up((c) => { c.isolation_forest.contamination = e.target.value === "auto" ? "auto" : Number(e.target.value); })}
            options={["auto", "0.01", "0.02", "0.05", "0.1"].map((v) => ({ value: v, label: v }))} />
          <SelectField label="Max samples" value={String(cfg.isolation_forest.max_samples)} onChange={(e) => up((c) => { c.isolation_forest.max_samples = e.target.value === "auto" ? "auto" : Number(e.target.value); })}
            options={["auto", "256", "512", "1024", "0.5", "1.0"].map((v) => ({ value: v, label: v }))} />
        </div>
      </fieldset>

      <fieldset className="form-group" disabled={cfg.models === "isolation_forest"}>
        <span className="t-overline c-muted">Autoencoder</span>
        {cfg.models === "isolation_forest" ? <span className="t-caption c-secondary">Not used: training the Isolation Forest only.</span> : null}
        <div className="fields fields-2">
          <SelectField label="Architecture" value={archKey(cfg.autoencoder.hidden_layers, cfg.autoencoder.latent_dim)}
            onChange={(e) => up((c) => { c.autoencoder.hidden_layers = ARCHS[e.target.value].hidden; c.autoencoder.latent_dim = ARCHS[e.target.value].latent; })}
            options={Object.keys(ARCHS).map((k) => ({ value: k, label: archLabel(k) }))} />
          <TextField label="Max epochs" inputMode="numeric" value={String(cfg.autoencoder.epochs)} error={errs.epochs}
            onChange={(e) => up((c) => { c.autoencoder.epochs = num(e.target.value); })} />
        </div>
        <div className="fields fields-3">
          <TextField label="Batch size" inputMode="numeric" value={String(cfg.autoencoder.batch_size)} error={errs.batch}
            onChange={(e) => up((c) => { c.autoencoder.batch_size = num(e.target.value); })} />
          <TextField label="Learning rate" inputMode="decimal" value={String(cfg.autoencoder.learning_rate)} error={errs.lr}
            onChange={(e) => up((c) => { c.autoencoder.learning_rate = num(e.target.value); })} />
          <SelectField label="Train on" value={cfg.autoencoder.train_on_normal_only ? "normal" : "all"} onChange={(e) => up((c) => { c.autoencoder.train_on_normal_only = e.target.value === "normal"; })}
            options={[{ value: "normal", label: "Normal rows only" }, { value: "all", label: "All rows" }]} />
        </div>
        <div className="fields fields-2">
          <SelectField label="Error weighting" value={cfg.autoencoder.error_weighting} onChange={(e) => up((c) => { c.autoencoder.error_weighting = e.target.value as "uniform" | "standardized"; })}
            options={[{ value: "standardized", label: "Standardised per feature" }, { value: "uniform", label: "Uniform (plain MSE)" }]} />
          <TextField label="Input noise" inputMode="decimal" value={String(cfg.autoencoder.noise_std)} error={errs.noise} hint="0 = off · > 0 = denoising AE"
            onChange={(e) => up((c) => { c.autoencoder.noise_std = num(e.target.value); })} />
        </div>
      </fieldset>

      <div className="form-group">
        <span className="t-overline c-muted">Hybrid fusion</span>
        <div className="fields fields-3">
          <SelectField label="Normalisation" value={cfg.fusion.normalization} onChange={(e) => up((c) => { c.fusion.normalization = e.target.value as TrainingConfig["fusion"]["normalization"]; })}
            options={[{ value: "log_sigmoid", label: "Log sigmoid" }, { value: "robust_sigmoid", label: "Robust sigmoid" }, { value: "minmax", label: "Min–max" }]} />
          <SelectField label="Fusion weight α" value={alphaMode} onChange={(e) => setAlphaMode(e.target.value)}
            disabled={cfg.models !== "hybrid"} hint={cfg.models !== "hybrid" ? "Hybrid only" : undefined}
            options={[{ value: "tune", label: "Tune on validation" }, ...["0.25", "0.5", "0.75"].map((v) => ({ value: v, label: `Fixed ${v}` }))]} />
          <SelectField label="Alert threshold" value={cfg.fusion.alert_rate ? `rate:${cfg.fusion.alert_rate}` : cfg.fusion.threshold_metric}
            hint={cfg.fusion.alert_rate ? `α is still tuned for ${cfg.fusion.threshold_metric === "youden" ? "Youden J" : cfg.fusion.threshold_metric.toUpperCase()}` : undefined}
            onChange={(e) => up((c) => {
              const v = e.target.value;
              if (v.startsWith("rate:")) c.fusion.alert_rate = Number(v.slice(5));
              else { c.fusion.alert_rate = null; c.fusion.threshold_metric = v as "f1" | "f2" | "youden"; }
            })}
            options={ALERT_RULES} />
        </div>
      </div>

      <div className="form-group">
        <span className="t-overline c-muted">Hyperparameter search</span>
        <div className="fields fields-3">
          <SelectField label="Search" value={cfg.tuning.enabled ? "on" : "off"}
            onChange={(e) => up((c) => { c.tuning.enabled = e.target.value === "on"; })}
            options={[{ value: "off", label: "Off" }, { value: "on", label: "On" }]} />
          <SelectField label="Objective" value={cfg.tuning.metric} disabled={!cfg.tuning.enabled}
            onChange={(e) => up((c) => { c.tuning.metric = e.target.value as "pr_auc" | "roc_auc"; })}
            options={[{ value: "pr_auc", label: "Validation PR-AUC" }, { value: "roc_auc", label: "Validation ROC-AUC" }]} />
        </div>
        <span className="t-caption c-secondary">
          On: tries {ifCandidates} Isolation Forest and {aeCandidates} autoencoder settings, fitted on train and scored on labelled validation rows (test untouched), then retrains the best. About {ifCandidates + aeCandidates} extra model fits; it may or may not raise test F1.
        </span>
      </div>

      <div className="form-group">
        <span className="t-overline c-muted">After training</span>
        <label className="checkbox">
          <input type="checkbox" checked={activate} onChange={(e) => setActivate(e.target.checked)} />
          Activate after training
        </label>
        <span className="t-caption c-secondary">
          {!hasActive ? "No model is active yet, so the new model will serve detection as soon as it is trained."
            : activate ? "The new model will replace the active model for detection as soon as it is trained."
            : "Off because a model is already active: the new model is saved for comparison and the active one keeps serving detection. Activate it later from the Model registry."}
        </span>
      </div>

      <div className="hstack">
        <span className="t-caption c-muted grow">
          Runs as a background job{typeof lastRun?.timings_sec?.total === "number" ? ` · last run took ${fmtSeconds(lastRun.timings_sec.total)} for ${fmtInt(lastRun.n_records)} records` : ""}
        </span>
        <Button onClick={() => { if (defaults.data) setCfg(structuredClone(defaults.data)); setAlphaMode("tune"); }}>Reset</Button>
        <Button variant="primary" icon={<Play size={16} />} loading={submitting || busy} disabled={invalid} onClick={submit}>{busy ? "Training…" : "Train model"}</Button>
      </div>
    </Card>
  );
}

function tuningDetail(t: TuningReport): string {
  const c = t.chosen!;
  const n = (t.isolation_forest_trials?.length ?? 0) + (t.autoencoder_trials?.length ?? 0);
  return `${n} candidates · ${t.metric === "roc_auc" ? "ROC-AUC" : "PR-AUC"} · chose ${c.isolation_forest.n_estimators} trees, `
    + `max_samples ${c.isolation_forest.max_samples} · AE ${c.autoencoder.architecture.join("→")}, noise ${c.autoencoder.noise_std}`
    + (typeof t.seconds === "number" ? ` · ${fmtSeconds(t.seconds)}` : "");
}

// ------------------------------------------------------------------ latest run (live job stages or the selected model's summary)
function RunCard({ job, md, live }: { job: Job | null; md?: ModelMetadata; live: boolean }) {
  if (live && job) {
    const stages = job.progress ?? [];
    return (
      <Card aria-live="polite">
        <CardHeader title="Training in progress" subtitle={`Job ${job.id.slice(0, 8)} · started ${fmtRelative(job.started_at ?? job.created_at)}`} />
        <div className="steps">
          {stages.length === 0 ? <Step state="running" title="Queued" /> : stages.map((s) => (
            <Step key={s.stage} state={s.status === "done" ? "done" : s.status === "failed" ? "failed" : "running"} title={s.stage} detail={s.detail ?? undefined} />
          ))}
        </div>
      </Card>
    );
  }
  if (!md) return <Card><CardHeader title="Latest training run" subtitle="No model selected" /><EmptyState title="Nothing trained yet" text="Training stages appear here while a model trains." /></Card>;
  const test = md.evaluation?.test;
  const ae = md.autoencoder;
  return (
    <Card>
      <CardHeader title="Latest training run" subtitle={`${md.version} · finished in ${md.timings_sec.total?.toFixed(1)} s`} />
      <div className="steps">
        <Step state="done" title="Contextual features extracted" detail={`${md.features.model_inputs.length} model inputs · ${fmtInt(md.n_records)} events · ${fmtInt(md.n_users)} users`} />
        <Step state="done" title="Preprocessor fitted on train" detail={`train ${fmtInt(md.split.counts.train)} · validation ${fmtInt(md.split.counts.validation)} · test ${fmtInt(md.split.counts.test)}`} />
        {md.tuning?.enabled ? (
          <Step state="done" title={md.tuning.skipped ? "Hyperparameter search skipped" : "Hyperparameters tuned on validation"}
            detail={md.tuning.skipped || !md.tuning.chosen ? md.tuning.note ?? "" : tuningDetail(md.tuning)} />
        ) : null}
        {md.isolation_forest ? (
          <Step state="done" title="Isolation Forest trained" detail={`${String(md.isolation_forest.n_estimators ?? "")} trees · ${md.timings_sec.isolation_forest_fit?.toFixed(1)} s`} />
        ) : null}
        {ae ? (
          <Step state="done" title="Autoencoder trained" detail={`${ae.epochs_run} epochs${ae.epochs_run < ae.max_epochs ? " (early stop)" : ""} · ${ae.error_weighting ?? "uniform"} error · ${fmtInt(md.split.autoencoder_training_rows)} rows${ae.trained_on ? ` · ${String(ae.trained_on)}` : ""}`} />
        ) : null}
        {(md.models ?? "hybrid") === "hybrid" ? (
          <Step state="done" title="Fusion calibrated on validation" detail={`α = ${md.fusion.alpha.toFixed(2)} · threshold τ = ${fmtScore(md.fusion.threshold)} · ${md.fusion.selection.strategy}`} />
        ) : (
          <Step state="done" title="Threshold calibrated on validation" detail={`threshold τ = ${fmtScore(md.fusion.threshold)} · ${md.fusion.selection.strategy}`} />
        )}
        <Step state="done" title="Evaluated on test split" detail={test ? `${fmtInt(md.split.counts.test)} records · hybrid F1 ${fmtScore(test.hybrid.f1)}` : "no labels: suspicious share only"} />
      </div>
    </Card>
  );
}

function Step({ state, title, detail }: { state: "done" | "running" | "failed"; title: string; detail?: string }) {
  const Icon = state === "done" ? CircleCheck : state === "failed" ? CircleX : LoaderCircle;
  return (
    <div className="step">
      <span className={`step-icon step-${state}`}><Icon size={18} className={state === "running" ? "spin" : undefined} aria-hidden /></span>
      <div>
        <div className="t-small-strong">{title}</div>
        {detail ? <div className="t-caption c-secondary">{detail}</div> : null}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ fusion formula + α search
function FusionCard({ md, loading }: { md?: ModelMetadata; loading: boolean }) {
  if (loading) return <LoadingCard lines={5} />;
  if (!md) return null;
  const f = md.fusion;
  const metricKey = Object.keys(f.alpha_grid?.[0] ?? {}).find((k) => k !== "alpha" && k !== "threshold");
  const pts = metricKey ? f.alpha_grid.map((g) => ({ alpha: g.alpha, value: g[metricKey] })) : [];
  return (
    <Card>
      <CardHeader title="Hybrid score fusion" subtitle={metricKey ? `Weight α selected by maximising validation ${metricKey.toUpperCase()}` : f.selection.strategy} />
      <div className="formula">
        final = <span style={{ color: "var(--model-if)" }}>{f.alpha.toFixed(2)}</span> × IF_norm + <span style={{ color: "var(--model-ae-text)" }}>{f.beta.toFixed(2)}</span> × AE_norm ≥ {fmtScore(f.threshold)} <span className="c-danger">→ suspicious</span>
      </div>
      {pts.length > 1 ? <AlphaCurve points={pts} selected={f.alpha} /> : <span className="t-caption c-secondary">No labelled validation data: α is fixed and the threshold flags the top share of validation scores.</span>}
    </Card>
  );
}

// ------------------------------------------------------------------ comparison table (FR-10)
function ComparisonCard({ md, version }: { md?: ModelMetadata; version: string | null }) {
  const rows = useMemo(() => (md ? rowsOf(md) : []), [md]);
  const imp = md?.fusion_improvement;
  const best = useMemo(() => Math.max(0, ...rows.map((r) => r.f1)), [rows]);
  return (
    <Card>
      <CardHeader title="Model comparison · test split" subtitle={md ? `Same ${fmtInt(md.split.counts.test)} records and the same threshold-selection procedure for every model` : "Loading…"}
        action={version ? <Link className="btn btn-secondary" href={`/reports/?version=${encodeURIComponent(version)}`}>Open report</Link> : undefined} />
      {!md ? <LoadingCard lines={3} /> : rows.length === 0 ? <EmptyState title="No labelled test split" text="Supervised metrics need a label column in the training dataset." /> : (
        <>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Model</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">F1-score</th><th className="num">FPR</th><th className="num">ROC-AUC</th><th className="num">TP / FP</th></tr></thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.key} className={r.key === "hybrid" && r.f1 >= best ? "best" : undefined}>
                    <td><span className="legend-item" style={{ color: "inherit" }}><span className="swatch" style={{ background: MODEL_COLORS[r.key] }} />{r.model}</span></td>
                    <td className="num mono-strong">{fmtScore(r.precision)}</td>
                    <td className="num mono-strong">{fmtScore(r.recall)}</td>
                    <td className="num mono-strong">{fmtScore(r.f1)}</td>
                    <td className="num mono-strong">{fmtRate(r.false_positive_rate)}</td>
                    <td className="num mono-strong">{fmtScore(r.roc_auc)}</td>
                    <td className="num mono-strong">{fmtInt(r.tp)} / {fmtInt(r.fp)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {imp ? (
            <Notice tone={imp.f1_gain_over_best_single >= 0 ? "info" : "warning"}>
              {imp.f1_gain_over_best_single > 0.001
                ? `Hybrid F1 ${fmtScore(imp.hybrid_f1)} is +${imp.f1_gain_over_best_single.toFixed(3)} above the best single model (${fmtScore(imp.best_single_model_f1)}).`
                : imp.f1_gain_over_best_single >= -0.001
                  ? `Hybrid matches the best single model (F1 ${fmtScore(imp.hybrid_f1)} vs ${fmtScore(imp.best_single_model_f1)}).`
                  : `Hybrid F1 ${fmtScore(imp.hybrid_f1)} is ${imp.f1_gain_over_best_single.toFixed(3)} below the best single model on this split.`}
              {" "}α = {md.fusion.alpha.toFixed(2)} puts {md.fusion.alpha < 0.5 ? "most weight on the Autoencoder" : md.fusion.alpha > 0.5 ? "most weight on the Isolation Forest" : "equal weight on both models"}. No accuracy is guaranteed in advance; re-measure on your own labelled logs.
            </Notice>
          ) : null}
        </>
      )}
    </Card>
  );
}

function MatricesCard({ md }: { md?: ModelMetadata }) {
  const test = md?.evaluation?.test;
  return (
    <Card>
      <CardHeader title="Confusion matrices · test split" subtitle="Rows = ground truth · columns = prediction" />
      {!test ? <EmptyState title="No labelled test split" /> : (
        <div className="row" style={{ gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 16 }}>
          {(["isolation_forest", "autoencoder", "hybrid"] as const).map((k) => {
            const cm = test[k]?.confusion_matrix;
            if (!cm) return null;
            return (
              <div key={k} className="form-group" style={{ gap: 8 }}>
                <span className="legend-item"><span className="swatch" style={{ background: MODEL_COLORS[k] }} />{k === "isolation_forest" ? "Isolation Forest" : k === "autoencoder" ? "Autoencoder" : "Hybrid"}</span>
                <div className="cm">
                  {([["tn", "TN", cm.tn], ["fp", "FP", cm.fp], ["fn", "FN", cm.fn], ["tp", "TP", cm.tp]] as const).map(([cls, l, v]) => (
                    <div key={l} className={cls}><span className="t-mono-strong">{fmtInt(v)}</span><span className="t-caption c-secondary">{l}</span></div>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      )}
      {md ? <span className="t-caption c-muted">Trained {fmtRelative(md.created_at)} · split {md.split.strategy} · {fmtDuration(md.split.ranges.test.start, md.split.ranges.test.end) ? `test period ${fmtRange(md.split.ranges.test.start, md.split.ranges.test.end)}` : ""}</span> : null}
    </Card>
  );
}
