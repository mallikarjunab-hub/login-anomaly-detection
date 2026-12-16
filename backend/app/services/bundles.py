"""Model hand-over: export a trained model version as one zip, and import such a zip into another installation.

A bundle holds the model files, the evaluation report and charts, the training log, a README for the recipient and a
manifest with the SHA-256 of every file. Import checks the whole archive before anything is written to the model
folder: allowed file names only (no paths, no traversal), size limits, checksums, a well-formed and unused version
name and a supported feature schema; then it loads the model once as a final check.

Model files are Python pickles (joblib) and Keras files, and loading a pickle can run code. Checksums prove the zip
was not damaged or altered after export, not who made it. Import is therefore administrator-only, and the README and
the dashboard say to import bundles only from people you trust.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from app import __version__
from app.config import get_settings
from app.core import db
from app.core.security import pseudonym_key
from app.features.extractor import FEATURE_SCHEMA_VERSION
from app.ml.artifacts import load_bundle
from app.services.runs import Conflict, InvalidRequest, get_bundle, get_model

FORMAT = "lad-model-bundle"
FORMAT_VERSION = 1
VERSION_RE = re.compile(r"^v\d{8}-\d{6}-[0-9a-f]{4}$")
MODEL_FILES = {"metadata.json", "config.json", "extractor.joblib", "preprocessor.joblib", "isolation_forest.joblib",
               "autoencoder.joblib", "autoencoder.keras", "fusion.joblib", "training.log"}
REPORT_FILE_RE = re.compile(r"^[A-Za-z0-9_-]+\.(png|md|json)$")
MAX_EXPANSION = 50  # uncompressed / compressed; far above real bundles, far below a zip bomb


def key_fingerprint() -> str:
    """One-way fingerprint of the pseudonym key: tells two installs apart without revealing the key."""
    return hashlib.sha256(pseudonym_key()).hexdigest()[:16]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _readme(manifest: Dict[str, Any]) -> str:
    md = manifest["model"]
    mode = {"hybrid": "Hybrid (Isolation Forest + Autoencoder, score fusion)",
            "isolation_forest": "Isolation Forest only", "autoencoder": "Autoencoder only"}[md["models"]]
    rows = "\n".join(f"  {r['model']:<46s} precision {r['precision']:.4f}  recall {r['recall']:.4f}  "
                     f"F1 {r['f1']:.4f}  FPR {r['false_positive_rate']:.4f}" for r in md.get("comparison_test") or [])
    return f"""Login anomaly detection - trained model {manifest['version']}
{'=' * 60}
Models:        {mode}
Trained:       {md['created_at']} on {md['n_records']:,} login records of {md['n_users']:,} users
Exported:      {manifest['exported_at']} from app version {manifest['app_version']}

Test-split results (labels were used only to choose thresholds on the validation split):
{rows or '  (the training data had no labelled test split)'}

Contents
  model/training.log   every training stage with timestamps, autoencoder loss per epoch, final metrics
  model/metadata.json  configuration, features, thresholds and all metrics, readable as text
  model/config.json    the exact training settings (re-train with: python -m app.cli train --config config.json)
  model/*.joblib, model/autoencoder.keras   the trained model itself
  report/report.md     evaluation report with charts (report/*.png)
  manifest.json        SHA-256 checksum of every file

Use it
  Dashboard: Models & evaluation -> Model registry -> Import model, then Activate.
  Command line: python -m app.cli import-model {manifest['version']}.zip

Notes
  * Scores indicate unusual behaviour, not confirmed attacks.
  * The model remembers each user's behaviour under pseudonymised tokens. They only match your data if your
    installation uses the same pseudonym key (LAD_PSEUDONYM_KEY); otherwise every user starts as new.
  * Model files can run code when loaded. Import bundles only from people you trust.
"""


def export_model(version: str) -> Tuple[bytes, str]:
    """Zip of one model version; returns (bytes, file name)."""
    get_model(version)  # 404 for unknown versions
    settings = get_settings()
    model_dir, report_dir = settings.models_dir / version, settings.reports_dir / version
    md = get_bundle(version).metadata
    files: Dict[str, bytes] = {}
    for p in sorted(model_dir.iterdir()):
        if p.is_file() and p.name in MODEL_FILES:
            files[f"model/{p.name}"] = p.read_bytes()
    if report_dir.exists():
        for p in sorted(report_dir.iterdir()):
            if p.is_file() and REPORT_FILE_RE.match(p.name):
                files[f"report/{p.name}"] = p.read_bytes()
    model_info: Dict[str, Any] = {k: md.get(k) for k in ("created_at", "n_records", "n_users", "has_labels",
                                                         "comparison_test", "fusion_improvement", "timings_sec")}
    model_info["models"] = md.get("models") or "hybrid"  # versions trained before single-model modes are hybrids
    manifest = {
        "format": FORMAT, "format_version": FORMAT_VERSION, "version": version,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "app_version": __version__, "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "pseudonym_key_fingerprint": key_fingerprint(),
        "model": model_info,
        "files": {name: _sha256(data) for name, data in files.items()},
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2, default=str))
        z.writestr("README.txt", _readme(manifest))
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue(), f"{version}.zip"


def _check_archive(z: zipfile.ZipFile, size: int) -> Dict[str, Any]:
    infos = z.infolist()
    names = [i.filename for i in infos]
    if len(set(names)) != len(names):
        raise InvalidRequest("the bundle has duplicate file names")
    for info in infos:
        name = info.filename
        parts = name.split("/")
        ok = (name in ("manifest.json", "README.txt")
              or (len(parts) == 2 and parts[0] == "model" and parts[1] in MODEL_FILES)
              or (len(parts) == 2 and parts[0] == "report" and REPORT_FILE_RE.match(parts[1]) is not None))
        if not ok or info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:  # no dirs, no symlinks
            raise InvalidRequest(f"unexpected file in bundle: {name!r}")
    total = sum(i.file_size for i in infos)
    if total > MAX_EXPANSION * max(size, 1) or total > 4 * 1024 ** 3:
        raise InvalidRequest("the bundle expands to an implausible size; refusing to unpack it")
    if "manifest.json" not in names:
        raise InvalidRequest("not a model bundle: manifest.json is missing")
    try:
        manifest = json.loads(z.read("manifest.json"))
    except ValueError as e:
        raise InvalidRequest(f"manifest.json is not valid JSON: {e}") from e
    if manifest.get("format") != FORMAT or manifest.get("format_version") != FORMAT_VERSION:
        raise InvalidRequest("not a model bundle of this application (unknown format)")
    version = str(manifest.get("version", ""))
    if not VERSION_RE.match(version):
        raise InvalidRequest(f"invalid model version in manifest: {version!r}")
    schema = manifest.get("feature_schema_version")
    if not isinstance(schema, int) or schema > FEATURE_SCHEMA_VERSION:
        raise InvalidRequest(f"the bundle needs feature schema {schema}; this installation supports up to "
                             f"{FEATURE_SCHEMA_VERSION}. Update the application first.")
    listed = manifest.get("files") or {}
    present = {n for n in names if n.startswith(("model/", "report/"))}
    if set(listed) != present:
        raise InvalidRequest("the bundle's files do not match its manifest (files missing or added after export)")
    for name, digest in listed.items():
        if _sha256(z.read(name)) != digest:
            raise InvalidRequest(f"checksum mismatch for {name}: the bundle was damaged or changed after export")
    for required in ("model/metadata.json", "model/config.json", "model/extractor.joblib", "model/preprocessor.joblib",
                     "model/fusion.joblib"):
        if required not in present:
            raise InvalidRequest(f"the bundle is incomplete: {required} is missing")
    return manifest


def import_model(data: bytes) -> Dict[str, Any]:
    """Validate and install a bundle as an inactive model version; returns the registry entry and warnings."""
    settings = get_settings()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise InvalidRequest(f"the bundle is larger than the upload limit ({settings.max_upload_mb} MB)")
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise InvalidRequest("not a zip file") from e
    with z:
        manifest = _check_archive(z, len(data))
        version = manifest["version"]
        with db.session() as conn:
            if conn.execute("SELECT 1 FROM models WHERE version = ?", (version,)).fetchone():
                raise Conflict(f"model {version} already exists in this installation")
        model_dir, report_dir = settings.models_dir / version, settings.reports_dir / version
        if model_dir.exists():
            raise Conflict(f"a model folder for {version} already exists; remove it first")
        written: List[Path] = []
        try:
            model_dir.mkdir(parents=True)
            written.append(model_dir)
            for name in manifest["files"]:
                kind, fname = name.split("/")
                target_dir = model_dir if kind == "model" else report_dir
                target_dir.mkdir(parents=True, exist_ok=True)
                if target_dir == report_dir and report_dir not in written:
                    written.append(report_dir)
                (target_dir / fname).write_bytes(z.read(name))
            bundle = load_bundle(version)  # final check: the files form a loadable model
        except Exception as e:
            for d in written:
                shutil.rmtree(d, ignore_errors=True)
            if isinstance(e, (InvalidRequest, Conflict)):
                raise
            raise InvalidRequest(f"the bundle could not be loaded as a model: {e}") from e

    warnings: List[str] = []
    same_key = manifest.get("pseudonym_key_fingerprint") == key_fingerprint()
    if not same_key:
        warnings.append("This installation uses a different pseudonym key than the one the model was trained with, "
                        "so the user baselines inside the model will not match your users: every user is scored "
                        "as new. Scores still work; set the same LAD_PSEUDONYM_KEY on both installs to carry "
                        "baselines over.")
    md = bundle.metadata
    summary = {
        "models": md.get("models", "hybrid"), "alpha": bundle.fusion.alpha, "threshold": bundle.fusion.threshold,
        "review": md.get("review"), "comparison_test": md.get("comparison_test"),
        "fusion_improvement": md.get("fusion_improvement"), "split": md.get("split"), "n_records": md.get("n_records"),
        "has_labels": md.get("has_labels"), "timings_sec": md.get("timings_sec"),
        "imported": {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "app_version": manifest["app_version"],
                     "exported_at": manifest["exported_at"], "same_pseudonym_key": same_key},
    }
    with db.session() as conn:
        conn.execute(
            "INSERT INTO models (version, created_at, dataset_id, is_active, config, summary, artifact_dir) "
            "VALUES (?, ?, NULL, 0, ?, ?, ?)",
            (version, md.get("created_at") or db.utcnow_iso(), bundle.config.model_dump_json(),
             json.dumps(summary, default=str), str(model_dir)),
        )
    return {"model": get_model(version), "warnings": warnings}
