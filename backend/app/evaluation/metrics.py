"""Anomaly-detection metrics (FR-10, section 6.4)."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "tp": int(((y_pred == 1) & (y_true == 1)).sum()),
        "fp": int(((y_pred == 1) & (y_true == 0)).sum()),
        "tn": int(((y_pred == 0) & (y_true == 0)).sum()),
        "fn": int(((y_pred == 0) & (y_true == 1)).sum()),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Precision, recall, F1 and false-positive rate (+ ROC-AUC / PR-AUC when scores are given).

    * Precision = TP / (TP + FP): share of flagged logins that are truly abnormal.
    * Recall    = TP / (TP + FN): share of abnormal logins that were flagged.
    * F1        = harmonic mean of precision and recall.
    * FPR       = FP / (FP + TN): share of normal logins wrongly flagged.
    """
    c = confusion(y_true, y_pred)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    out: Dict[str, Any] = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "accuracy": round((tp + tn) / max(len(y_true), 1), 4),
        "support_abnormal": tp + fn,
        "support_normal": tn + fp,
        "flagged": tp + fp,
        "confusion_matrix": c,
    }
    if scores is not None:
        y = np.asarray(y_true).astype(int)
        if 0 < y.sum() < len(y):
            out["roc_auc"] = round(float(roc_auc_score(y, scores)), 4)
            out["pr_auc"] = round(float(average_precision_score(y, scores)), 4)
        else:
            out["roc_auc"] = None
            out["pr_auc"] = None
    return out


def f_beta(precision: float, recall: float, beta: float) -> float:
    b2 = beta * beta
    denom = b2 * precision + recall
    return (1 + b2) * precision * recall / denom if denom else 0.0
