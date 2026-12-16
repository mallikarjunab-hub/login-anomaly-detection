"use client";

import { useState } from "react";
import { Play } from "lucide-react";
import { api } from "@/lib/api";
import { refreshSummary, useAsync, useJob } from "@/lib/hooks";
import { fmtInt } from "@/lib/format";
import { Modal } from "@/components/ui/Modal";
import { Button } from "@/components/ui/Button";
import { SelectField } from "@/components/ui/Field";
import { Notice } from "@/components/ui/Notice";
import { useToast } from "@/components/ui/Toast";

/** Score a stored dataset with a trained model (FR-07) as a background job. */
export function RunDetectionModal({ onClose, onDone }: { onClose: () => void; onDone: (runId: number) => void }) {
  const toast = useToast();
  const datasets = useAsync(() => api.datasets(), []);
  const models = useAsync(() => api.models(), []);
  const [datasetChoice, setDatasetId] = useState<string>("");
  const [versionChoice, setVersion] = useState<string>("");
  // defaults (first dataset, active model) are derived until the user picks something
  const datasetId = datasetChoice || (datasets.data?.length ? String(datasets.data[0].id) : "");
  const version = versionChoice || (models.data?.length ? (models.data.find((m) => m.is_active) ?? models.data[0]).version : "");
  const [useHistory, setUseHistory] = useState("true");
  const [jobId, setJobId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const job = useJob(jobId, (j) => {
    setBusy(false);
    refreshSummary();
    if (j.status === "succeeded") {
      const id = Number((j.result as { run_id?: number } | null)?.run_id);
      toast.success(`Detection run #${id} finished.`);
      onDone(id);
    } else toast.error(j.error ?? "Detection failed.");
  });
  const submit = async () => {
    setBusy(true);
    try {
      const { job: j } = await api.detect({ dataset_id: Number(datasetId), model_version: version, use_history: useHistory === "true" });
      setJobId(j.id);
    } catch (e) { setBusy(false); toast.error(e); }
  };
  const stage = job?.progress?.[job.progress.length - 1]?.stage;
  const noModels = models.data && models.data.length === 0;
  return (
    <Modal title="Run detection" subtitle="Score every login in a stored dataset with a trained model" onClose={onClose}
      actions={<>
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="primary" icon={<Play size={16} />} loading={busy} disabled={!datasetId || !version} onClick={submit}>Run detection</Button>
      </>}>
      {noModels ? <Notice tone="warning">No trained model yet. Train one under Models &amp; evaluation first.</Notice> : null}
      <SelectField label="Dataset" value={datasetId} onChange={(e) => setDatasetId(e.target.value)}
        options={(datasets.data ?? []).map((d) => ({ value: String(d.id), label: `#${d.id} · ${d.name} (${fmtInt(d.n_rows)})` }))} />
      <SelectField label="Model version" value={version} onChange={(e) => setVersion(e.target.value)}
        options={(models.data ?? []).map((m) => ({ value: m.version, label: `${m.version}${m.is_active ? " · active" : ""}` }))} />
      <SelectField label="User history" value={useHistory} onChange={(e) => setUseHistory(e.target.value)}
        hint="Continuing from the training history avoids flagging every user as new in a later month."
        options={[{ value: "true", label: "Continue from the model's learned baselines" }, { value: "false", label: "Start from empty history" }]} />
      {busy ? (
        <div className="form-group">
          <div className="progress indeterminate"><div className="progress-fill" /></div>
          <span className="t-caption c-secondary">{stage ?? "Queued"}…</span>
        </div>
      ) : null}
    </Modal>
  );
}
