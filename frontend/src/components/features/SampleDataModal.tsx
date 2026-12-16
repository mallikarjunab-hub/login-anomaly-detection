"use client";

import { useState, type ChangeEvent } from "react";
import { Activity } from "lucide-react";
import { api } from "@/lib/api";
import { refreshSummary } from "@/lib/hooks";
import type { Dataset } from "@/lib/types";
import { Modal } from "@/components/ui/Modal";
import { Button } from "@/components/ui/Button";
import { TextField } from "@/components/ui/Field";
import { Notice } from "@/components/ui/Notice";
import { useToast } from "@/components/ui/Toast";

/** Generate a labelled synthetic dataset (6 attack scenarios) for demos and evaluation. */
export function SampleDataModal({ onClose, onDone }: { onClose: () => void; onDone: (d: Dataset) => void }) {
  const toast = useToast();
  const [f, setF] = useState({ name: "", n_users: "60", days: "45", anomaly_rate: "0.02", seed: "7", start: "2026-01-05" });
  const [busy, setBusy] = useState(false);
  const set = (k: keyof typeof f) => (e: ChangeEvent<HTMLInputElement>) => setF((s) => ({ ...s, [k]: e.target.value }));
  const errors = {
    n_users: !(Number(f.n_users) >= 5 && Number(f.n_users) <= 5000) ? "Between 5 and 5,000" : null,
    days: !(Number(f.days) >= 7 && Number(f.days) <= 730) ? "Between 7 and 730" : null,
    anomaly_rate: !(Number(f.anomaly_rate) > 0 && Number(f.anomaly_rate) < 0.3) ? "Above 0 and below 0.3" : null,
    start: !/^\d{4}-\d{2}-\d{2}$/.test(f.start) ? "Use YYYY-MM-DD" : null,
  };
  const invalid = Object.values(errors).some(Boolean);
  const submit = async () => {
    setBusy(true);
    try {
      const res = await api.createSample({
        n_users: Number(f.n_users), days: Number(f.days), anomaly_rate: Number(f.anomaly_rate), seed: Number(f.seed) || 7,
        start: f.start, name: f.name.trim() || undefined,
      });
      toast.success(res.message || "Synthetic dataset created.");
      refreshSummary();
      onDone(res.dataset);
    } catch (e) { toast.error(e); } finally { setBusy(false); }
  };
  return (
    <Modal title="Generate synthetic dataset" subtitle="Labelled login activity with 6 attack scenarios" onClose={onClose}
      actions={<>
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="primary" icon={<Activity size={16} />} loading={busy} disabled={invalid} onClick={submit}>Generate</Button>
      </>}>
      <TextField label="Dataset name" placeholder="synthetic-60u-45d" value={f.name} onChange={set("name")} maxLength={120} />
      <div className="fields fields-2">
        <TextField label="Users" inputMode="numeric" value={f.n_users} onChange={set("n_users")} error={errors.n_users} />
        <TextField label="Days" inputMode="numeric" value={f.days} onChange={set("days")} error={errors.days} />
        <TextField label="Anomaly rate" inputMode="decimal" value={f.anomaly_rate} onChange={set("anomaly_rate")} error={errors.anomaly_rate} />
        <TextField label="Start date" value={f.start} onChange={set("start")} error={errors.start} />
      </div>
      <TextField label="Random seed" inputMode="numeric" value={f.seed} onChange={set("seed")} hint="Same seed → same users and events." />
      <Notice>Scenarios: credential stuffing, brute force, impossible travel, new device + location, odd-hour access, high-frequency bursts.</Notice>
    </Modal>
  );
}
