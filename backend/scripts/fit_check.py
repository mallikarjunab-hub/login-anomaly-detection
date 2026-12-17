"""Overfitting / underfitting check for a trained model version, read from what training stored.

    python scripts/fit_check.py <version> [--json]

Two independent signs are checked, neither of which needs anything hard-coded about a data set:

1. Autoencoder loss: training loss against validation loss (early stopping watches the second). A validation
   loss far above the training loss means the network memorised the training logins (overfitting). A loss that was
   still falling when training hit the epoch limit means it stopped too early (underfitting).
2. Detection quality per split: ROC-AUC and PR-AUC on train, validation and test. The models never see labels,
   so a train score well above the test score means the fit does not carry over to later logins (overfitting); a
   ROC-AUC near 0.5 on every split means the model found no signal at all (underfitting).

The verdict thresholds are printed with the numbers so the reader can judge them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402

LOSS_GAP = 0.10      # validation loss more than 10% above training loss
AUC_DROP = 0.05      # ROC-AUC on test more than 0.05 below train
AUC_FLOOR = 0.60     # ROC-AUC below this on every split: no usable signal
STILL_FALLING = 0.01  # loss still improving by more than 1% over the last 3 epochs at the epoch limit


def check(version: str) -> dict:
    meta = json.loads((get_settings().models_dir / version / "metadata.json").read_text())
    out: dict = {"version": version, "split": meta.get("split"), "findings": []}
    ae = meta.get("autoencoder")
    if ae:
        tr, va = ae["final_train_loss"], ae["final_val_loss"]
        hist = ae.get("loss_history", {}).get("val_loss") or []
        gap = (va - tr) / tr if tr else 0.0
        hit_limit = ae["epochs_run"] >= ae["max_epochs"]
        falling = len(hist) >= 4 and hist[-4] > 0 and (hist[-4] - hist[-1]) / hist[-4] > STILL_FALLING
        out["autoencoder_loss"] = {"train": round(tr, 5), "validation": round(va, 5), "gap_pct": round(100 * gap, 1),
                                   "epochs_run": ae["epochs_run"], "max_epochs": ae["max_epochs"],
                                   "parameters": ae.get("parameters"), "layer_units": ae.get("layer_units")}
        if gap > LOSS_GAP:
            out["findings"].append(f"overfitting sign: autoencoder validation loss is {100 * gap:.0f}% above training loss")
        if hit_limit and falling:
            out["findings"].append("underfitting sign: autoencoder loss was still falling at the epoch limit")
    table = {}
    for split in ("train", "validation", "test"):
        ev = (meta.get("evaluation") or {}).get(split) or {}
        row = {}
        for name in ("isolation_forest", "autoencoder", "hybrid"):
            m = ev.get(name)
            if m:
                row[name] = {k: m.get(k) for k in ("roc_auc", "pr_auc", "precision", "recall", "f1", "false_positive_rate",
                                                   "support_abnormal", "support_normal", "flagged")}
        if row:
            table[split] = row
    out["by_split"] = table
    for name in ("isolation_forest", "autoencoder", "hybrid"):
        auc = {s: (table.get(s, {}).get(name) or {}).get("roc_auc") for s in ("train", "validation", "test")}
        if all(v is not None for v in auc.values()):
            if auc["train"] - auc["test"] > AUC_DROP:
                out["findings"].append(f"overfitting sign: {name} ROC-AUC falls from {auc['train']:.3f} (train) "
                                       f"to {auc['test']:.3f} (test)")
            if max(auc.values()) < AUC_FLOOR:
                out["findings"].append(f"underfitting sign: {name} ROC-AUC is below {AUC_FLOOR} on every split")
    out["verdict"] = "no sign of overfitting or underfitting" if not out["findings"] else "; ".join(out["findings"])
    out["rules"] = {"loss_gap": LOSS_GAP, "auc_drop": AUC_DROP, "auc_floor": AUC_FLOOR, "still_falling": STILL_FALLING}
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("version")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    r = check(a.version)
    if a.json:
        print(json.dumps(r, indent=2))
        return 0
    print(f"model {r['version']}")
    if "autoencoder_loss" in r:
        L = r["autoencoder_loss"]
        print(f"autoencoder loss: train {L['train']}  validation {L['validation']}  gap {L['gap_pct']}%  "
              f"epochs {L['epochs_run']}/{L['max_epochs']}  weights {L['parameters']}")
    print(f"\n{'split':11s} {'model':17s} {'roc_auc':>8s} {'pr_auc':>8s} {'prec':>7s} {'recall':>7s} {'f1':>7s} {'fpr':>7s} {'attacks':>8s}")
    for split, row in r["by_split"].items():
        for name, m in row.items():
            f = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "   -  "  # noqa: E731
            print(f"{split:11s} {name:17s} {f(m['roc_auc']):>8s} {f(m['pr_auc']):>8s} {f(m['precision']):>7s} "
                  f"{f(m['recall']):>7s} {f(m['f1']):>7s} {f(m['false_positive_rate']):>7s} {m['support_abnormal']:>8}")
    print(f"\nverdict: {r['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
