"""Model performance evaluation report (deliverables 11 & 12).

Writes ``artifacts/reports/<version>/report.md`` plus PNG charts:
comparison bars, precision-recall curves, score distributions, alpha search,
autoencoder loss curve and confusion matrices.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.ml.artifacts import ModelBundle  # noqa: E402

COLORS = {"isolation_forest": "#2a6fdb", "autoencoder": "#e08a1e", "hybrid": "#1f9d6b"}
NAMES = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder", "hybrid": "Hybrid"}
SCORE_COL = {"isolation_forest": "if_score", "autoencoder": "ae_score", "hybrid": "hybrid_score"}


def _save(fig, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def write_model_report(bundle: ModelBundle, results: pd.DataFrame, records: pd.DataFrame) -> Dict[str, str]:
    md = bundle.metadata
    out_dir = get_settings().reports_dir / bundle.version
    out_dir.mkdir(parents=True, exist_ok=True)
    charts: Dict[str, str] = {}
    labels = records["label"].to_numpy(dtype=float)
    test = (results["split"].to_numpy() == "test") & ~np.isnan(labels)
    y_test = labels[test].astype(int)
    has_eval = test.sum() > 0 and 0 < y_test.sum() < len(y_test)
    comparison = md.get("comparison_test") or []

    if has_eval and comparison:
        # 1. metric comparison
        fig, ax = plt.subplots(figsize=(8, 4.2))
        metrics = ["precision", "recall", "f1", "false_positive_rate"]
        rows = [r for r in comparison if r["key"] in NAMES]  # only the detectors this version has
        keys = [r["key"] for r in rows]
        x = np.arange(len(metrics))
        w = 0.26
        for i, r in enumerate(rows):
            vals = [r[m] for m in metrics]
            bars = ax.bar(x + (i - (len(rows) - 1) / 2) * w, vals, w, label=NAMES[r["key"]], color=COLORS[r["key"]])
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
        ax.set_xticks(x, ["Precision", "Recall", "F1-score", "False positive rate"])
        ax.set_ylim(0, 1.08)
        ax.set_title("Test-split performance: individual models vs hybrid" if "hybrid" in keys
                     else f"Test-split performance: {NAMES[keys[0]]} only")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        charts["comparison"] = _save(fig, out_dir / "comparison.png")

        # 2. precision-recall curves
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for key in keys:
            p, r, _ = precision_recall_curve(y_test, results.loc[test, SCORE_COL[key]].astype(float))
            ax.plot(r, p, label=NAMES[key], color=COLORS[key], lw=1.8)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-recall curves (test split)")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        charts["pr_curves"] = _save(fig, out_dir / "pr_curves.png")

        # 3. score distributions by ground truth
        fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.6), sharey=False, squeeze=False)
        thr = {"isolation_forest": bundle.fusion.if_threshold, "autoencoder": bundle.fusion.ae_threshold, "hybrid": bundle.fusion.threshold}
        for ax, key in zip(axes[0], keys):
            s = results.loc[test, SCORE_COL[key]].to_numpy(float)
            bins = np.linspace(0, 1, 41)
            ax.hist(s[y_test == 0], bins=bins, alpha=0.75, color="#9aa5b1", label="normal (truth)", density=True)
            ax.hist(s[y_test == 1], bins=bins, alpha=0.75, color="#d64545", label="abnormal (truth)", density=True)
            ax.axvline(thr[key], color="black", ls="--", lw=1, label="threshold")
            ax.set_title(NAMES[key])
            ax.set_xlabel("normalised score")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0][0].legend(frameon=False, fontsize=7)
        charts["score_distributions"] = _save(fig, out_dir / "score_distributions.png")

        # 4. confusion matrices
        fig, axes = plt.subplots(1, len(rows), figsize=(3.4 * len(rows), 3.2), squeeze=False)
        for ax, r in zip(axes[0], rows):
            cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
            ax.imshow(cm, cmap="Blues")
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, str(v), ha="center", va="center", color="black", fontsize=10)
            ax.set_xticks([0, 1], ["pred normal", "pred suspicious"], fontsize=8)
            ax.set_yticks([0, 1], ["true normal", "true abnormal"], fontsize=8)
            ax.set_title(NAMES[r["key"]], fontsize=10)
        charts["confusion_matrices"] = _save(fig, out_dir / "confusion_matrices.png")

    # 5. alpha search on validation
    grid = md["fusion"].get("alpha_grid") or []
    if len(grid) > 1:
        metric = bundle.config.fusion.threshold_metric
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot([g["alpha"] for g in grid], [g[metric] for g in grid], marker="o", ms=3, color=COLORS["hybrid"])
        ax.axvline(bundle.fusion.alpha, color="black", ls="--", lw=1)
        ax.set_xlabel("alpha (Isolation Forest weight);  beta = 1 - alpha")
        ax.set_ylabel(f"validation {metric.upper()}")
        ax.set_title(f"Fusion weight search (selected alpha = {bundle.fusion.alpha:.2f})")
        ax.spines[["top", "right"]].set_visible(False)
        charts["alpha_search"] = _save(fig, out_dir / "alpha_search.png")

    # 6. AE loss
    hist = bundle.autoencoder.history if bundle.autoencoder is not None else {}
    if hist.get("loss"):
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(hist["loss"], label="train")
        if hist.get("val_loss"):
            ax.plot(hist["val_loss"], label="validation")
        ax.set_xlabel("epoch")
        ax.set_ylabel("MSE")
        ax.set_yscale("log")
        ax.set_title("Autoencoder training loss")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        charts["ae_loss"] = _save(fig, out_dir / "ae_loss.png")

    # 7. activity by hour (whole dataset, normal vs suspicious)
    hours = records["ts"].dt.hour.to_numpy()
    susp = results["is_suspicious"].to_numpy() == 1
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(range(24), np.bincount(hours[~susp], minlength=24), color="#9aa5b1", label="normal")
    ax.bar(range(24), np.bincount(hours[susp], minlength=24), bottom=np.bincount(hours[~susp], minlength=24), color="#d64545", label="suspicious")
    ax.set_xlabel("hour of day")
    ax.set_ylabel("logins")
    ax.set_title("Login activity by hour")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    charts["activity_by_hour"] = _save(fig, out_dir / "activity_by_hour.png")

    report_md = _markdown(bundle, comparison, charts, has_eval)
    (out_dir / "report.md").write_text(report_md)
    (out_dir / "metrics.json").write_text(json.dumps(md.get("evaluation"), indent=2, default=str))
    out: Dict[str, Any] = {"directory": str(out_dir), "markdown": "report.md", "charts": charts}
    return out


def _table(headers: List[str], rows: List[List[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def _markdown(bundle: ModelBundle, comparison: List[Dict[str, Any]], charts: Dict[str, str], has_eval: bool) -> str:
    md = bundle.metadata
    f = md["fusion"]
    ae = md["autoencoder"]
    iff = md["isolation_forest"]
    sp = md["split"]
    mode = md.get("models", "hybrid")
    mode_text = {"hybrid": "Hybrid (Isolation Forest + Autoencoder with score fusion)",
                 "isolation_forest": "Isolation Forest only (trained on its own; no autoencoder, no fusion)",
                 "autoencoder": "Autoencoder only (trained on its own; no Isolation Forest, no fusion)"}[mode]
    parts = [
        f"# Model evaluation report: `{bundle.version}`",
        "",
        f"Created {md['created_at']} from dataset #{md['dataset_id']} "
        f"({md['n_records']} login records, {md['n_users']} users, labels: {'yes' if md['has_labels'] else 'no'}).",
        "",
        "> Scores indicate **behavioural abnormality**, not confirmed malicious activity.",
        "",
        f"Trained models: **{mode_text}**.",
        "",
        "## 1. Data split (leakage-free)",
        f"Strategy: **{sp['strategy']}**. Preprocessing, Isolation Forest, the Autoencoder and the score normalisers "
        "are fitted on *train* only; fusion weight and thresholds are chosen on *validation*; all models are compared on *test*.",
        "",
        _table(["split", "records", "from", "to"],
               [[s, sp["counts"][s], sp["ranges"][s]["start"], sp["ranges"][s]["end"]] for s in ("train", "validation", "test")]),
        "",
        f"Autoencoder training rows (normal only when labelled): {sp['autoencoder_training_rows']}.",
        "",
        "## 2. Contextual features",
        "Numeric: " + ", ".join(f"`{x}`" for x in md["features"]["numeric"]),
        "",
        "Categorical (one-hot): " + (", ".join(f"`{x}`" for x in md["features"]["categorical"]) or "none"),
        "",
        f"Model input dimension: {len(md['features']['model_inputs'])}. Users with fewer than "
        f"{bundle.config.features.min_history} prior logins have baseline-dependent features neutralised "
        "(handled separately, not auto-flagged).",
        "",
        "## 3. Models",
    ]
    if iff:
        parts += ["### Isolation Forest", _table(["parameter", "value"], [[k, v] for k, v in iff.items()]), ""]
    if ae:
        parts += ["### Autoencoder", _table(["parameter", "value"], [[k, v] for k, v in ae.items() if k != "layer_units"]), ""]
    if mode == "hybrid":
        parts += ["### Hybrid fusion",
                  f"`{f['formula']}` with **alpha = {f['alpha']:.2f}**, beta = {f['beta']:.2f}, "
                  f"hybrid threshold = **{f['threshold']:.4f}**.", "",
                  f"Selection: {f['selection'].get('strategy')}. Individual thresholds: IF = {f['if_threshold']:.4f}, "
                  f"AE = {f['ae_threshold']:.4f}. Normalisation: {bundle.config.fusion.normalization} (fitted on train scores).",
                  ""]
    else:
        parts += ["### Threshold",
                  f"`{f['formula']}`; threshold = **{f['threshold']:.4f}**. Selection: {f['selection'].get('strategy')}. "
                  f"Normalisation: {bundle.config.fusion.normalization} (fitted on train scores).", ""]
    tuning = md.get("tuning") or {}
    if tuning.get("enabled"):
        parts.append("### Hyperparameter search (validation split)")
        if tuning.get("skipped"):
            parts += [tuning["note"], ""]
        else:
            m = tuning["metric"]
            parts += [f"Objective: validation {m} on {tuning['validation_rows']:,} labelled rows "
                      f"({tuning['validation_positives']} abnormal); {tuning['seconds']} s. {tuning['note']}", ""]
            if tuning["isolation_forest_trials"]:
                parts += [_table(["n_estimators", "max_samples", "max_features", m],
                                 [[r["n_estimators"], r["max_samples"], r["max_features"], f"{r[m]:.4f}"]
                                  for r in tuning["isolation_forest_trials"]]), ""]
            if tuning["autoencoder_trials"]:
                parts += [_table(["autoencoder layers", "input noise", m, "epochs run"],
                                 [[" → ".join(map(str, r["architecture"])), r["noise_std"], f"{r[m]:.4f}", r["epochs_run"]]
                                  for r in tuning["autoencoder_trials"]]), ""]
            chosen = "; ".join(f"{k.replace('_', ' ')} {v}" for k, v in tuning["chosen"].items())
            parts += [f"Chosen: {chosen}. A better validation ranking does not guarantee a better test F1; compare with "
                      f"an untuned run.", ""]
    if "alpha_search" in charts:
        parts += [f"![alpha search]({charts['alpha_search']})", ""]
    if "ae_loss" in charts:
        parts += [f"![autoencoder loss]({charts['ae_loss']})", ""]
    parts.append("## 4. Evaluation on the test split")
    if has_eval and comparison:
        parts += [
            _table(["model", "precision", "recall", "F1", "FPR", "ROC-AUC", "PR-AUC", "TP", "FP", "TN", "FN"],
                   [[r["model"], r["precision"], r["recall"], r["f1"], r["false_positive_rate"], r["roc_auc"], r["pr_auc"],
                     r["tp"], r["fp"], r["tn"], r["fn"]] for r in comparison]),
            "",
            ("Thresholds for all three models were tuned on the validation split with the same procedure; "
             if mode == "hybrid" else "The threshold was tuned on the validation split; ")
            + ("the last row shows Isolation Forest's built-in contamination rule for reference."
               if any(r["key"] == "isolation_forest_native" for r in comparison) else "the test split was not used for it."),
            "",
        ]
        imp = md.get("fusion_improvement")
        if imp:
            verdict = "improves on" if imp["hybrid_beats_both_on_f1"] else "does not improve on"
            parts += [f"**Conclusion:** on this dataset the hybrid model {verdict} the best single model "
                      f"(F1 {imp['hybrid_f1']:.4f} vs {imp['best_single_model_f1']:.4f}, "
                      f"gain {imp['f1_gain_over_best_single']:+.4f}).", ""]
        for key in ("comparison", "pr_curves", "score_distributions", "confusion_matrices"):
            if key in charts:
                parts += [f"![{key}]({charts[key]})", ""]
    else:
        parts += ["The dataset has no ground-truth labels in the test split, so precision, recall, F1 and FPR "
                  "cannot be computed. Upload a labelled dataset (e.g. an `is_anomaly` column) to evaluate.", ""]
    if "activity_by_hour" in charts:
        parts += ["## 5. Detection overview", f"![activity by hour]({charts['activity_by_hour']})", "",
                  f"Flagged {md['prediction_summary']['n_suspicious']} of {md['prediction_summary']['n_records']} records "
                  f"({md['prediction_summary']['suspicious_pct']}%).", ""]
    review = md.get("review") or {}
    if review.get("enabled"):
        ps = md["prediction_summary"]
        parts += ["## 6. Review level (unusual login hour)",
                  f"Logins the model treats as normal but that happen at an hour the user almost never uses are "
                  f"put in a lower-severity **Review** list instead of raising an alert. Threshold: hour surprise >= "
                  f"{review['threshold']:.3f} (calibrated so {review['target_rate']:.2%} of normal training logins would "
                  f"reach it). {ps.get('n_review', 0)} records ({ps.get('review_pct', 0)}%) are in Review.", ""]
        test = (md.get("evaluation") or {}).get("test") or {}
        rl = test.get("review_level")
        if rl and rl.get("hybrid_recall") is not None:
            parts += [f"On the test split Review holds {rl['abnormal_in_review']} labelled-abnormal and "
                      f"{rl['normal_in_review']} normal logins; recall of hybrid alert + Review together is "
                      f"{rl['hybrid_or_review_recall']:.4f} (hybrid alone {rl['hybrid_recall']:.4f}).", ""]
    return "\n".join(parts)
