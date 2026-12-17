"""Training / detection orchestration with persistence (Layers 1, 3, 4).

Ties the pure ML pipeline to SQLite and the artifact store:

* ``train_on_dataset``  -> trains, saves the bundle, registers the model, stores a
  'training' detection run (scores for every record, tagged with its split) and
  writes the evaluation report.
* ``detect_on_dataset`` -> scores a dataset with a stored model and stores a
  'detection' run. Baselines continue from the model's history unless the
  dataset is the one the model was trained on.
"""
from __future__ import annotations

import copy
import json
import logging
import shutil
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from app.config import TrainingConfig, get_settings
from app.core import db
from app.data.ingestion import get_dataset, load_records
from app.features.extractor import ContextFeatureExtractor
from app.ml.artifacts import ModelBundle, load_bundle
from app.pipeline.core import score_features, summarize_predictions
from app.pipeline.training import TrainingError, evaluate_results, train

log = logging.getLogger(__name__)
_train_lock = threading.Lock()
_cache_lock = threading.Lock()
_bundle_cache: OrderedDict[str, ModelBundle] = OrderedDict()
BUNDLE_CACHE_SIZE = 3  # each bundle holds a Keras model + per-user baselines; keep memory bounded
ProgressFn = Callable[[str, Optional[str]], None]


def _no_progress(stage: str, detail: Optional[str] = None) -> None:
    """Default progress callback: report nothing."""


class NotFound(Exception):  # noqa: N818 - public name used by the API layer
    pass


# ---------------------------------------------------------------------------- models

def get_bundle(version: str) -> ModelBundle:
    with _cache_lock:
        if version in _bundle_cache:
            _bundle_cache.move_to_end(version)
            return _bundle_cache[version]
    bundle = load_bundle(version)
    _cache_put(bundle)
    return bundle


def _cache_put(bundle: ModelBundle) -> None:
    with _cache_lock:
        _bundle_cache[bundle.version] = bundle
        _bundle_cache.move_to_end(bundle.version)
        while len(_bundle_cache) > BUNDLE_CACHE_SIZE:
            _bundle_cache.popitem(last=False)


def train_on_dataset(dataset_id: int, cfg: Optional[TrainingConfig] = None, activate: bool = True,
                     progress: Optional[ProgressFn] = None) -> Dict[str, Any]:
    ds = get_dataset(dataset_id)
    if ds is None:
        raise NotFound(f"dataset {dataset_id} not found")
    cfg = cfg or TrainingConfig()
    progress = progress or _no_progress
    if not _train_lock.acquire(blocking=False):
        raise TrainingError("another training job is already running; try again when it finishes")
    try:
        progress("Loading dataset", f"{ds['name']} · {ds['n_rows']:,} records")
        records = load_records(dataset_id)
        result = train(records, ds["available_attributes"], cfg, dataset_id=dataset_id, progress=progress)
    finally:
        _train_lock.release()
    progress("Saving model and writing report", None)
    bundle = result.bundle
    bundle.save()
    _cache_put(bundle)

    md = bundle.metadata
    summary = {
        "models": md.get("models", "hybrid"),
        "alpha": bundle.fusion.alpha,
        "threshold": bundle.fusion.threshold,
        "review": md.get("review"),
        "comparison_test": md["comparison_test"],
        "fusion_improvement": md["fusion_improvement"],
        "split": md["split"],
        "n_records": md["n_records"],
        "has_labels": md["has_labels"],
        "timings_sec": md["timings_sec"],
    }
    with db.session() as conn:
        if activate:
            conn.execute("UPDATE models SET is_active = 0")
        conn.execute(
            "INSERT INTO models (version, created_at, dataset_id, is_active, config, summary, artifact_dir) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (bundle.version, db.utcnow_iso(), dataset_id, int(activate), cfg.model_dump_json(), json.dumps(summary, default=str), str(bundle.directory)),
        )
    run_id = _store_run(dataset_id, bundle, "training", records, result.results, result.evaluation)

    from app.evaluation.report import write_model_report  # matplotlib import is slow; keep lazy
    try:
        report_paths = write_model_report(bundle, result.results, records)
    except Exception as exc:  # the model is still usable without the report
        log.exception("report generation failed")
        report_paths = {"error": str(exc)}
    return {"model": get_model(bundle.version), "training_run_id": run_id, "report": report_paths}


def list_models() -> List[Dict[str, Any]]:
    with db.session() as conn:
        rows = conn.execute("SELECT version, created_at, dataset_id, is_active, summary FROM models ORDER BY created_at DESC").fetchall()
    out = db.rows_to_dicts(rows, ("summary",))
    for d in out:
        d["is_active"] = bool(d["is_active"])
    return out


def get_model(version: str) -> Dict[str, Any]:
    with db.session() as conn:
        row = conn.execute("SELECT * FROM models WHERE version = ?", (version,)).fetchone()
    d = db.row_to_dict(row, ("config", "summary"))
    if d is None:
        raise NotFound(f"model {version} not found")
    d["is_active"] = bool(d["is_active"])
    return d


def get_model_metadata(version: str) -> Dict[str, Any]:
    """The model's metadata.json. Read from the file, not through the bundle: loading a bundle unpickles every
    user's baseline (753 MB and 51 s for the 884k-account RBA model) only to return a 20 kB description."""
    m = get_model(version)
    with _cache_lock:
        cached = _bundle_cache.get(version)
    if cached is not None:
        return cached.metadata
    path = Path(m["artifact_dir"]) / "metadata.json"
    if path.is_file():
        return json.loads(path.read_text())
    return get_bundle(version).metadata


def active_model_version() -> Optional[str]:
    with db.session() as conn:
        row = conn.execute("SELECT version FROM models WHERE is_active = 1 ORDER BY created_at DESC LIMIT 1").fetchone()
    return row["version"] if row else None


def activate_model(version: str) -> Dict[str, Any]:
    get_model(version)
    with db.session() as conn:
        conn.execute("UPDATE models SET is_active = 0")
        conn.execute("UPDATE models SET is_active = 1 WHERE version = ?", (version,))
    return get_model(version)


class InvalidRequest(Exception):  # noqa: N818 - mirrors NotFound; maps to HTTP 422
    pass


class Conflict(Exception):  # noqa: N818 - mirrors NotFound; maps to HTTP 409
    """The request is valid but clashes with the current state (HTTP 409)."""


def delete_model(version: str) -> None:
    m = get_model(version)
    if m["is_active"]:
        # every detection without an explicit model uses the active one: never leave the system without it
        raise Conflict(f"model {version} is the active model; activate another model before deleting it")
    with db.session() as conn:
        conn.execute("DELETE FROM models WHERE version = ?", (version,))
    with _cache_lock:
        _bundle_cache.pop(version, None)
    shutil.rmtree(m["artifact_dir"], ignore_errors=True)
    shutil.rmtree(get_settings().reports_dir / version, ignore_errors=True)


# ---------------------------------------------------------------------------- detection

def detect_on_dataset(
    dataset_id: int,
    version: Optional[str] = None,
    alpha: Optional[float] = None,
    threshold: Optional[float] = None,
    use_history: bool = True,
    progress: Optional[ProgressFn] = None,
) -> Dict[str, Any]:
    progress = progress or _no_progress
    ds = get_dataset(dataset_id)
    if ds is None:
        raise NotFound(f"dataset {dataset_id} not found")
    version = version or active_model_version()
    if version is None:
        raise NotFound("no trained model available; train a model first")
    get_model(version)
    progress("Loading model and dataset", f"{version} · {ds['name']}")
    bundle = get_bundle(version)
    if alpha is not None and bundle.mode != "hybrid":
        raise InvalidRequest(f"model {version} is {bundle.mode.replace('_', ' ')} only: it has no fusion weight (alpha) to override")

    records = load_records(dataset_id)
    progress("Extracting contextual features", f"{len(records):,} login events")
    trained_on_same = bundle.metadata.get("dataset_id") == dataset_id
    if use_history and not trained_on_same:
        extractor = copy.deepcopy(bundle.extractor)  # continue from learned baselines, don't mutate the model
    else:
        extractor = ContextFeatureExtractor(bundle.config.features, bundle.extractor.attributes)
    # Only the attributes the model was trained with are used; others are ignored.
    feats = extractor.transform(records, update_state=True)
    for col in bundle.preprocessor.numeric + bundle.preprocessor.categorical:
        if col not in feats.columns:  # attribute missing in this dataset
            feats[col] = 0.0 if not col.startswith("cat_") else "unknown"

    eff_alpha = bundle.fusion.alpha if alpha is None else alpha
    progress({"hybrid": "Scoring with Isolation Forest, Autoencoder and fusion",
              "isolation_forest": "Scoring with the Isolation Forest",
              "autoencoder": "Scoring with the Autoencoder"}[bundle.mode], None)
    res = score_features(bundle, feats, alpha=alpha, threshold=threshold)
    res.insert(0, "split", None)
    labels = records["label"].to_numpy(dtype=float)
    evaluation = evaluate_results(res, labels, None) if np.any(~np.isnan(labels)) else None
    progress("Storing results", f"{int(res['is_suspicious'].sum()):,} suspicious · {int(res['is_review'].sum()):,} "
                                f"for review of {len(res):,}")
    run_id = _store_run(dataset_id, bundle, "detection", records, res, evaluation, alpha=eff_alpha, threshold=threshold)
    return get_run(run_id)


def _nullable(col: pd.Series, kind: type) -> List[Any]:
    """Column -> SQL values; a detector the model version lacks is stored as NULL, never as a placeholder number."""
    return [None if v is None or (isinstance(v, float) and np.isnan(v)) else kind(v) for v in col.tolist()]


def _store_run(dataset_id: int, bundle: ModelBundle, kind: str, records: pd.DataFrame, res: pd.DataFrame,
               evaluation: Optional[Dict[str, Any]], alpha: Optional[float] = None, threshold: Optional[float] = None) -> int:
    summ = summarize_predictions(res)
    with db.session() as conn:
        cur = conn.execute(
            "INSERT INTO detection_runs (created_at, dataset_id, model_version, kind, alpha, threshold, n_records, n_suspicious, "
            "n_review, metrics) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (db.utcnow_iso(), dataset_id, bundle.version, kind,
             bundle.fusion.alpha if alpha is None else alpha,
             bundle.fusion.threshold if threshold is None else threshold,
             summ["n_records"], summ["n_suspicious"], summ["n_review"], json.dumps(evaluation, default=str) if evaluation else None),
        )
        run_id = int(cur.lastrowid or 0)
        rows = zip(
            [run_id] * len(res), records["id"].astype(int).tolist(), res["split"].tolist(), res["history_status"].tolist(),
            _nullable(res["if_raw"], float), _nullable(res["if_score"], float), _nullable(res["if_pred"], int),
            _nullable(res["ae_error"], float), _nullable(res["ae_score"], float), _nullable(res["ae_pred"], int),
            res["hybrid_score"].astype(float).tolist(), res["is_suspicious"].astype(int).tolist(),
            res["is_review"].astype(int).tolist(), res["hour_surprise"].astype(float).tolist(), res["reasons"].tolist(),
        )
        conn.executemany(
            "INSERT INTO detection_results (run_id, record_id, split, history_status, if_raw, if_score, if_pred, ae_error, ae_score, "
            "ae_pred, hybrid_score, is_suspicious, is_review, hour_surprise, reasons) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    from app.services import analytics  # late import: analytics imports this module
    analytics.dashboard(run_id)  # build the Overview data now, so the first visit does not wait for it
    return run_id


def list_runs(dataset_id: Optional[int] = None) -> List[Dict[str, Any]]:
    sql = ("SELECT r.id, r.created_at, r.dataset_id, d.name AS dataset_name, r.model_version, r.kind, r.alpha, r.threshold, "
           "r.n_records, r.n_suspicious, r.n_review, (r.metrics IS NOT NULL) AS has_metrics "
           "FROM detection_runs r LEFT JOIN datasets d ON d.id = r.dataset_id")
    params: tuple = ()
    if dataset_id is not None:
        sql += " WHERE r.dataset_id = ?"
        params = (dataset_id,)
    with db.session() as conn:
        rows = conn.execute(sql + " ORDER BY r.id DESC", params).fetchall()
    out = db.rows_to_dicts(rows)
    for d in out:
        d["has_metrics"] = bool(d["has_metrics"])
        d["suspicious_pct"] = round(100.0 * d["n_suspicious"] / d["n_records"], 3) if d["n_records"] else 0.0
        d["review_pct"] = round(100.0 * d["n_review"] / d["n_records"], 3) if d["n_records"] else 0.0
    return out


def get_run(run_id: int) -> Dict[str, Any]:
    with db.session() as conn:
        row = conn.execute("SELECT r.*, d.name AS dataset_name, d.has_labels AS dataset_has_labels FROM detection_runs r "
                           "LEFT JOIN datasets d ON d.id = r.dataset_id WHERE r.id = ?", (run_id,)).fetchone()
    d = db.row_to_dict(row, ("metrics",))
    if d is None:
        raise NotFound(f"detection run {run_id} not found")
    d["suspicious_pct"] = round(100.0 * d["n_suspicious"] / d["n_records"], 3) if d["n_records"] else 0.0
    d["review_pct"] = round(100.0 * d["n_review"] / d["n_records"], 3) if d["n_records"] else 0.0
    return d


def delete_run(run_id: int) -> None:
    get_run(run_id)
    with db.session() as conn:
        conn.execute("DELETE FROM detection_runs WHERE id = ?", (run_id,))


# ---------------------------------------------------------------------------- system summary

def summary() -> Dict[str, Any]:
    """Counts + active model + latest run: what the dashboard shell needs on every page."""
    with db.session() as conn:
        counts = {
            "datasets": conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0],
            "models": conn.execute("SELECT COUNT(*) FROM models").fetchone()[0],
            "detection_runs": conn.execute("SELECT COUNT(*) FROM detection_runs").fetchone()[0],
            # stored rows per dataset; counting login_records itself scans the table (3 s for 12.8M rows)
            "login_records": conn.execute("SELECT COALESCE(SUM(n_rows), 0) FROM datasets").fetchone()[0],
        }
        latest = conn.execute("SELECT id FROM detection_runs ORDER BY (kind = 'detection') DESC, id DESC LIMIT 1").fetchone()
    version = active_model_version()
    active = None
    if version:
        m = get_model(version)
        summ = m.get("summary") or {}
        hybrid = next((r for r in summ.get("comparison_test") or [] if r.get("key") == "hybrid"), None)
        active = {"version": version, "created_at": m["created_at"], "dataset_id": m["dataset_id"],
                  "models": summ.get("models", "hybrid"), "alpha": summ.get("alpha"), "threshold": summ.get("threshold"),
                  "test_f1": hybrid["f1"] if hybrid else None}
    return {"counts": counts, "active_model": active, "latest_run_id": latest[0] if latest else None}
