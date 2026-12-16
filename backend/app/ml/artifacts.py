"""Versioned model bundle: everything needed to score new logins identically (NFR 9.2, 9.4).

Directory layout (``artifacts/models/<version>/``)::

    metadata.json        human-readable: config, features, architecture, thresholds, metrics
    extractor.joblib     feature extractor incl. per-user behavioural baselines
    preprocessor.joblib  fitted imputers / scaler / one-hot encoder
    isolation_forest.joblib   (absent in an autoencoder-only version)
    autoencoder.joblib   AE wrapper (config + training history; absent in an Isolation-Forest-only version)
    autoencoder.keras    Keras weights
    fusion.joblib        fitted normalisers, alpha, thresholds, mode (hybrid / isolation_forest / autoencoder)
    training.log         timestamped stages, autoencoder epochs and final metrics of the training run
"""
from __future__ import annotations

import json
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np

from app.config import TrainingConfig, get_settings
from app.features.extractor import ContextFeatureExtractor
from app.features.preprocessing import FeaturePreprocessor
from app.ml.autoencoder import AutoencoderDetector
from app.ml.fusion import HybridFusion
from app.ml.isolation_forest import IsolationForestDetector


def new_version() -> str:
    return datetime.now(timezone.utc).strftime("v%Y%m%d-%H%M%S-") + secrets.token_hex(2)


@dataclass
class ModelBundle:
    version: str
    config: TrainingConfig
    extractor: ContextFeatureExtractor
    preprocessor: FeaturePreprocessor
    isolation_forest: Optional[IsolationForestDetector]
    autoencoder: Optional[AutoencoderDetector]
    fusion: HybridFusion
    metadata: Dict[str, Any] = field(default_factory=dict)
    training_log: Optional[str] = None  # written to training.log on save; not loaded back (served from the file)

    @property
    def directory(self) -> Path:
        return get_settings().models_dir / self.version

    @property
    def mode(self) -> str:
        return getattr(self.fusion, "mode", "hybrid")

    def score(self, X: np.ndarray, alpha: Optional[float] = None) -> Dict[str, Optional[np.ndarray]]:
        """Scores of the detectors this version has; a detector it was not trained with gives None."""
        if_raw = self.isolation_forest.anomaly_score(X) if self.isolation_forest is not None else None
        ae_raw = self.autoencoder.reconstruction_error(X) if self.autoencoder is not None else None
        out = self.fusion.score(if_raw, ae_raw, alpha)
        out["if_raw"] = if_raw
        out["ae_error"] = ae_raw
        out["if_native_pred"] = self.isolation_forest.predict(X) if self.isolation_forest is not None else None
        return out

    def save(self) -> Path:
        d = self.directory
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.extractor, d / "extractor.joblib")
        joblib.dump(self.preprocessor, d / "preprocessor.joblib")
        if self.isolation_forest is not None:
            joblib.dump(self.isolation_forest, d / "isolation_forest.joblib")
        if self.autoencoder is not None:
            joblib.dump(self.autoencoder, d / "autoencoder.joblib")
            self.autoencoder.save(d)
        joblib.dump(self.fusion, d / "fusion.joblib")
        (d / "config.json").write_text(self.config.model_dump_json(indent=2))
        (d / "metadata.json").write_text(json.dumps(self.metadata, indent=2, default=_json_default))
        if self.training_log:
            (d / "training.log").write_text(self.training_log)
        return d


def load_bundle(version: str) -> ModelBundle:
    d = get_settings().models_dir / version
    if not d.exists():
        raise FileNotFoundError(f"model {version} not found")
    ae: Optional[AutoencoderDetector] = None
    if (d / "autoencoder.joblib").exists():
        ae = joblib.load(d / "autoencoder.joblib")
        ae.load(d)
    iforest = joblib.load(d / "isolation_forest.joblib") if (d / "isolation_forest.joblib").exists() else None
    fusion: HybridFusion = joblib.load(d / "fusion.joblib")
    if (fusion.uses_if and iforest is None) or (fusion.uses_ae and ae is None):
        raise FileNotFoundError(f"model {version} is incomplete: a detector file for mode {fusion.mode!r} is missing")
    return ModelBundle(
        version=version,
        config=TrainingConfig.model_validate_json((d / "config.json").read_text()),
        extractor=joblib.load(d / "extractor.joblib"),
        preprocessor=joblib.load(d / "preprocessor.joblib"),
        isolation_forest=iforest,
        autoencoder=ae,
        fusion=fusion,
        metadata=json.loads((d / "metadata.json").read_text()),
    )


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
