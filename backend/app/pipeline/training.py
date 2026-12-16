"""End-to-end training & evaluation (section 6, FR-05..FR-07, FR-10).

1. Contextual features are extracted causally over the whole dataset in time order.
2. Records are split train / validation / test (chronologically by default).
3. The preprocessor is fitted on train only.
4. Isolation Forest is fitted on train; the Autoencoder on train rows that are
   normal (when labels exist) or on all train rows ("predominantly normal").
5. Score normalisers are fitted on train scores; alpha and all thresholds are
   chosen on validation.
6. IF, AE and hybrid are evaluated on the same untouched test split.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.config import TrainingConfig
from app.evaluation.metrics import classification_metrics
from app.features.extractor import ContextFeatureExtractor
from app.features.preprocessing import FeaturePreprocessor
from app.ml.artifacts import ModelBundle, new_version
from app.ml.autoencoder import AutoencoderDetector, DeviceUnavailableError
from app.ml.fusion import HybridFusion
from app.ml.isolation_forest import IsolationForestDetector
from app.pipeline.core import fit_review_threshold, score_features, summarize_predictions
from app.pipeline.tuning import tune

log = logging.getLogger(__name__)
SPLITS = ("train", "validation", "test")


class TrainingError(Exception):
    pass


@dataclass
class TrainingResult:
    bundle: ModelBundle
    results: pd.DataFrame       # one row per record: scores, predictions, split
    evaluation: Dict[str, Any]  # metrics per split & model


def assign_splits(records: pd.DataFrame, cfg: TrainingConfig) -> np.ndarray:
    n = len(records)
    split = np.empty(n, dtype=object)
    if cfg.split.chronological:
        # records are sorted by time; cut at timestamps so one instant never straddles two splits
        n_train = int(n * cfg.split.train)
        n_val = int(n * (cfg.split.train + cfg.split.validation))
        split[:n_train] = "train"
        split[n_train:n_val] = "validation"
        split[n_val:] = "test"
    else:
        idx = np.arange(n)
        y = records["label"].fillna(0).astype(int).to_numpy()
        strat = y if 0 < y.sum() < n and y.sum() >= 3 else None
        test_frac = 1 - cfg.split.train - cfg.split.validation
        tr, rest = train_test_split(idx, train_size=cfg.split.train, random_state=cfg.random_state, stratify=strat)
        rel_val = cfg.split.validation / (cfg.split.validation + test_frac)
        va, te = train_test_split(rest, train_size=rel_val, random_state=cfg.random_state,
                                  stratify=strat[rest] if strat is not None else None)
        split[tr], split[va], split[te] = "train", "validation", "test"
    return split


def _labels(records: pd.DataFrame) -> np.ndarray:
    return records["label"].to_numpy(dtype=float)


def evaluate_results(res: pd.DataFrame, labels: np.ndarray, splits: Optional[np.ndarray]) -> Dict[str, Any]:
    """Metrics for IF / AE / hybrid on every split that has both classes labelled."""
    out: Dict[str, Any] = {}
    groups = {"all": np.ones(len(res), dtype=bool)}
    if splits is not None:
        groups = {s: splits == s for s in SPLITS}
    for name, mask in groups.items():
        m = mask & ~np.isnan(labels)
        y = labels[m].astype(int)
        if m.sum() == 0 or y.sum() == 0:
            out[name] = None
            continue
        r = res[m]
        block: Dict[str, Any] = {}
        if r["if_score"].notna().all():  # versions trained without a detector have empty (None) columns for it
            block["isolation_forest"] = classification_metrics(y, r["if_pred"].to_numpy(int), r["if_score"].to_numpy(float))
            block["isolation_forest_native"] = classification_metrics(y, r["if_native_pred"].to_numpy(int), r["if_score"].to_numpy(float))
        if r["ae_score"].notna().all():
            block["autoencoder"] = classification_metrics(y, r["ae_pred"].to_numpy(int), r["ae_score"].to_numpy(float))
        # "hybrid" = the final classification (the fused score, or the single detector's score in a single-model version)
        block["hybrid"] = classification_metrics(y, r["is_suspicious"].to_numpy(), r["hybrid_score"].to_numpy(float))
        out[name] = block
        # History-aware breakdown: how are users without an established baseline treated?
        ins = r["history_status"].to_numpy() == "insufficient"
        if ins.any():
            out[name]["hybrid_insufficient_history"] = classification_metrics(y[ins], r["is_suspicious"].to_numpy()[ins])
        if "is_review" in r:
            out[name]["review_level"] = review_metrics(y, r["is_suspicious"].to_numpy(), r["is_review"].to_numpy())
    return out


def review_metrics(y: np.ndarray, suspicious: np.ndarray, review: np.ndarray) -> Dict[str, Any]:
    """What the Review level adds on top of the hybrid alert (Review never changes the alert itself)."""
    y, s, rv = y.astype(bool), suspicious.astype(bool), review.astype(bool)
    n_abn, n_norm = int(y.sum()), int((~y).sum())
    flagged, hits = int(rv.sum()), int((rv & y).sum())
    return {
        "flagged": flagged,
        "abnormal_in_review": hits,
        "normal_in_review": flagged - hits,
        "precision": round(hits / flagged, 4) if flagged else None,
        "review_rate_of_normal": round((flagged - hits) / n_norm, 5) if n_norm else None,
        "hybrid_recall": round(int((s & y).sum()) / n_abn, 4) if n_abn else None,
        "hybrid_or_review_recall": round(int(((s | rv) & y).sum()) / n_abn, 4) if n_abn else None,
    }


def comparison_table(evaluation: Dict[str, Any], split: str = "test") -> List[Dict[str, Any]]:
    """One row per detector the version has; the "Hybrid" row only when both were fused."""
    block = evaluation.get(split)
    if not block:
        return []
    rows = []
    hybrid = "isolation_forest" in block and "autoencoder" in block
    for key, label in (
        ("isolation_forest", "Isolation Forest"),
        ("autoencoder", "Autoencoder"),
        ("hybrid", "Hybrid (IF + AE)"),
        ("isolation_forest_native", "Isolation Forest (sklearn contamination rule)"),
    ):
        if key not in block or (key == "hybrid" and not hybrid):
            continue
        m = block[key]
        rows.append({
            "model": label, "key": key,
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
            "false_positive_rate": m["false_positive_rate"],
            "roc_auc": m.get("roc_auc"), "pr_auc": m.get("pr_auc"),
            **m["confusion_matrix"],
        })
    return rows


def _noop(stage: str, detail: Optional[str] = None) -> None:
    pass


def _rows(a: Optional[np.ndarray], mask: np.ndarray) -> Optional[np.ndarray]:
    return a[mask] if a is not None else None


class TrainingLog:
    """Plain-text training log saved with the model (``training.log``): every stage with a UTC timestamp, the
    autoencoder's loss per epoch, and the final metrics. Stages are also forwarded to the job-progress callback,
    so the dashboard's live view and the saved log show the same steps."""

    def __init__(self, progress: Callable[[str, Optional[str]], None]):
        self._progress = progress
        self._lines: List[str] = []
        self._t0 = time.time()

    def line(self, text: str) -> None:
        stamp = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S")
        self._lines.append(f"{stamp} UTC  +{time.time() - self._t0:7.1f}s  {text}")

    def stage(self, stage: str, detail: Optional[str] = None) -> None:
        self.line(f"[stage] {stage}" + (f" · {detail}" if detail else ""))
        self._progress(stage, detail)

    def epoch(self, n: int, logs: Dict[str, float]) -> None:
        """Called by Keras as each autoencoder epoch finishes, so the timestamp is when that epoch ended."""
        val = f"  val_loss {logs['val_loss']:.6f}" if "val_loss" in logs else ""
        self.line(f"    epoch {n:3d}  loss {logs.get('loss', float('nan')):.6f}{val}")

    def summary(self, md: Dict[str, Any]) -> None:
        f = md["fusion"]
        self.line(f"model version {md['version']} · mode {md['models']} · alpha {f['alpha']:.2f} · threshold {f['threshold']:.4f}")
        for row in md.get("comparison_test") or []:
            self.line(f"test  {row['model']:<46s} precision {row['precision']:.4f}  recall {row['recall']:.4f}  "
                      f"f1 {row['f1']:.4f}  fpr {row['false_positive_rate']:.4f}  roc_auc {row['roc_auc'] or 0:.4f}")
        if not md.get("comparison_test"):
            self.line("test  no labelled abnormal rows in the test split: supervised metrics not available")
        ps = md["prediction_summary"]
        self.line(f"flagged {ps['n_suspicious']:,} of {ps['n_records']:,} records ({ps['suspicious_pct']}%) · "
                  f"total {md['timings_sec']['total']:.1f} s")

    def text(self) -> str:
        return "\n".join(self._lines) + "\n"


def train(records: pd.DataFrame, attributes: List[str], cfg: TrainingConfig,
          dataset_id: Optional[int] = None, verbose: int = 0,
          progress: Optional[Callable[[str, Optional[str]], None]] = None) -> TrainingResult:
    """``progress(stage, detail)`` is called at the start of each pipeline stage (used by background jobs)."""
    log = TrainingLog(progress or _noop)
    progress = log.stage
    t_start = time.time()
    mode = cfg.models
    use_if, use_ae = mode in ("hybrid", "isolation_forest"), mode in ("hybrid", "autoencoder")
    log.line(f"training mode: {mode} · {len(records):,} records · random_state {cfg.random_state}")
    if len(records) < 50:
        raise TrainingError(f"need at least 50 records to train, got {len(records)}")
    records = records.sort_values(["ts", "row_number"], kind="mergesort").reset_index(drop=True)
    labels = _labels(records)
    has_labels = bool(np.any(~np.isnan(labels)))

    # 1. features (causal)
    progress("Extracting contextual features", f"{len(records):,} login events")
    extractor = ContextFeatureExtractor(cfg.features, attributes)
    feats = extractor.transform(records, update_state=True)
    numeric = extractor.feature_names
    categorical = extractor.categorical_columns if cfg.features.include_categorical else []

    # 2. split
    splits = assign_splits(records, cfg)
    m_tr, m_va, m_te = (splits == s for s in SPLITS)
    if m_va.sum() < 10 or m_te.sum() < 10:
        raise TrainingError("validation and test splits need at least 10 records each; upload more data")
    if m_tr.sum() < 20:
        raise TrainingError("the training split needs at least 20 records; increase split.train or upload more data")

    # 3. preprocessing fitted on train only
    progress("Fitting preprocessor on the training split",
             f"train {int(m_tr.sum()):,} · validation {int(m_va.sum()):,} · test {int(m_te.sum()):,}")
    pre = FeaturePreprocessor(numeric, categorical, cfg.features.max_categories).fit(feats[m_tr])
    X = pre.transform(feats)

    # rows the autoencoder learns from: normal training rows (and normal validation rows for early stopping)
    ae_tr, ae_va = m_tr.copy(), m_va.copy()
    if cfg.autoencoder.train_on_normal_only and has_labels:
        normal = ~(labels == 1)
        ae_tr &= normal
        ae_va &= normal
    if use_ae and ae_tr.sum() < 10:
        raise TrainingError("fewer than 10 normal training records for the autoencoder; check the label column")

    # 4. optional hyperparameter search on validation (test split untouched)
    val_lab = m_va & ~np.isnan(labels)
    val_usable = bool(val_lab.sum()) and 0 < labels[val_lab].sum() < val_lab.sum()
    tuning_report: Dict[str, Any] = {"enabled": False}
    if cfg.tuning.enabled and not val_usable:
        tuning_report = {"enabled": True, "skipped": True,
                         "note": "Tuning was requested but the validation split has no labelled attacks (or no normal "
                                 "rows), so there is nothing to tune against; the configured parameters were used."}
    elif cfg.tuning.enabled:
        found = tune(X, m_tr, ae_tr, ae_va, val_lab, labels[val_lab].astype(int), cfg, progress, verbose)
        cfg = cfg.model_copy(update={"isolation_forest": found["isolation_forest"], "autoencoder": found["autoencoder"]})
        tuning_report = found["report"]

    # 4a. Isolation Forest on all training rows (unsupervised)
    iforest: Optional[IsolationForestDetector] = None
    t_if: Optional[float] = None
    if use_if:
        progress("Training Isolation Forest", f"{cfg.isolation_forest.n_estimators} trees · {int(m_tr.sum()):,} rows")
        t0 = time.time()
        iforest = IsolationForestDetector(cfg.isolation_forest, cfg.random_state).fit(X[m_tr])
        t_if = time.time() - t0
        log.line(f"Isolation Forest fitted in {t_if:.2f} s · {cfg.isolation_forest.model_dump()}")

    # 4b. Autoencoder on normal training rows
    ae: Optional[AutoencoderDetector] = None
    t_ae: Optional[float] = None
    if use_ae:
        progress("Training Autoencoder", f"{int(ae_tr.sum()):,} normal rows · up to {cfg.autoencoder.epochs} epochs")
        t0 = time.time()
        try:
            ae = AutoencoderDetector(cfg.autoencoder, cfg.random_state).fit(X[ae_tr], X[ae_va], verbose=verbose, on_epoch=log.epoch)
        except DeviceUnavailableError as e:
            raise TrainingError(str(e)) from e
        t_ae = time.time() - t0
        log.line(f"autoencoder device: {ae.device_reason}")
        if len(ae.history.get("loss", [])) < cfg.autoencoder.epochs:
            log.line(f"early stopping after {len(ae.history['loss'])} epochs (best weights restored)")
        log.line(f"autoencoder fitted in {t_ae:.2f} s · layers {cfg.autoencoder.hidden_layers} -> {cfg.autoencoder.latent_dim}")

    # 5. fusion: normalisers on train scores, alpha/thresholds on validation
    progress("Calibrating hybrid fusion on validation" if mode == "hybrid" else "Calibrating the threshold on validation",
             "normalisers on train · alpha and thresholds on validation" if mode == "hybrid"
             else "normaliser on train · threshold on validation")
    fusion = HybridFusion(cfg.fusion, mode)
    if_raw = iforest.anomaly_score(X) if iforest is not None else None
    ae_raw = ae.reconstruction_error(X) if ae is not None else None
    fusion.fit_normalizers(_rows(if_raw, m_tr), _rows(ae_raw, m_tr))
    if_n, ae_n = fusion.normalize(if_raw, ae_raw)
    if val_usable:
        fusion.calibrate(_rows(if_n, val_lab), _rows(ae_n, val_lab), labels[val_lab].astype(int))
    else:
        fusion.calibrate(_rows(if_n, m_va), _rows(ae_n, m_va), None)
    log.line(f"fusion: {fusion.to_dict()['formula']} · alpha {fusion.alpha:.2f} · threshold {fusion.threshold:.4f} · "
             f"{fusion.selection.get('strategy')}")

    version = new_version()
    bundle = ModelBundle(version, cfg, extractor, pre, iforest, ae, fusion)
    progress("Calibrating the Review level", f"target rate {cfg.review.target_rate:.2%} of normal training logins")
    review = fit_review_threshold(feats, m_tr, labels, cfg)
    bundle.metadata = {"review": review}

    # 6. score everything with the final configuration and evaluate per split
    progress("Scoring and evaluating on the test split",
             f"alpha = {fusion.alpha:.2f} · threshold = {fusion.threshold:.3f}" if mode == "hybrid"
             else f"threshold = {fusion.threshold:.3f}")
    res = score_features(bundle, feats)
    res.insert(0, "split", splits)
    evaluation = evaluate_results(res, labels, splits)

    split_counts = {s: int((splits == s).sum()) for s in SPLITS}
    split_ranges = {
        s: {"start": records.loc[splits == s, "ts"].min().isoformat(), "end": records.loc[splits == s, "ts"].max().isoformat()}
        for s in SPLITS
    }
    test_block = evaluation.get("test")
    improvement = None
    if test_block and mode == "hybrid":
        best_single = max(test_block["isolation_forest"]["f1"], test_block["autoencoder"]["f1"])
        improvement = {
            "hybrid_f1": test_block["hybrid"]["f1"],
            "best_single_model_f1": best_single,
            "f1_gain_over_best_single": round(test_block["hybrid"]["f1"] - best_single, 4),
            "hybrid_beats_both_on_f1": test_block["hybrid"]["f1"] > best_single,
        }

    bundle.metadata = {
        "version": version,
        "created_at": pd.Timestamp.utcnow().isoformat(),
        "dataset_id": dataset_id,
        "n_records": int(len(records)),
        "n_users": int(records["user_token"].nunique()),
        "has_labels": has_labels,
        "attributes_used": [a for a in attributes if a != "label"],
        "features": {"numeric": numeric, "categorical": categorical, "model_inputs": pre.output_feature_names},
        "split": {"strategy": "chronological" if cfg.split.chronological else "random-stratified",
                  "counts": split_counts, "ranges": split_ranges,
                  "autoencoder_training_rows": int(ae_tr.sum())},
        "models": mode,
        "isolation_forest": iforest.describe() if iforest is not None else None,
        "autoencoder": ae.describe() if ae is not None else None,
        "fusion": fusion.to_dict(),
        "review": review,
        "tuning": tuning_report,
        "evaluation": evaluation,
        "comparison_test": comparison_table(evaluation, "test"),
        "fusion_improvement": improvement,
        "timings_sec": {"isolation_forest_fit": round(t_if, 2) if t_if is not None else None,
                        "autoencoder_fit": round(t_ae, 2) if t_ae is not None else None,
                        "total": round(time.time() - t_start, 2)},
        "prediction_summary": summarize_predictions(res),
        "notes": [
            "Scores indicate behavioural abnormality, not confirmed malicious activity.",
            "Features use only past events (causal); baselines continue from this model's state on new data.",
        ],
    }
    log.summary(bundle.metadata)
    bundle.training_log = log.text()
    return TrainingResult(bundle=bundle, results=res, evaluation=evaluation)
