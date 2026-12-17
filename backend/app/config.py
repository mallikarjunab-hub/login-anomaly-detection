"""Central configuration.

Runtime settings (paths, secrets, limits) come from environment variables.
ML hyper-parameters live in ``TrainingConfig`` and can be overridden per
training request, so every trained model records exactly what it used.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator

BACKEND_ROOT = Path(__file__).resolve().parent.parent      # backend/
PROJECT_ROOT = BACKEND_ROOT.parent                          # repository root (data/, artifacts/, frontend/)


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


class Settings(BaseModel):
    """Process-wide settings, read once from the environment."""

    data_dir: Path
    artifacts_dir: Path
    db_path: Path
    secrets_dir: Path
    max_upload_mb: int = 100
    min_valid_rows: int = 50
    admin_api_key: Optional[str] = None
    jwt_ttl_minutes: int = 60

    @classmethod
    def from_env(cls) -> Settings:
        data_dir = _env_path("LAD_DATA_DIR", PROJECT_ROOT / "data")
        return cls(
            data_dir=data_dir,
            artifacts_dir=_env_path("LAD_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"),
            db_path=_env_path("LAD_DB_PATH", data_dir / "login_anomaly.db"),
            secrets_dir=_env_path("LAD_SECRETS_DIR", data_dir / "secrets"),
            max_upload_mb=int(os.environ.get("LAD_MAX_UPLOAD_MB", "100")),
            min_valid_rows=int(os.environ.get("LAD_MIN_VALID_ROWS", "50")),
            admin_api_key=os.environ.get("LAD_ADMIN_API_KEY") or None,
            jwt_ttl_minutes=int(os.environ.get("LAD_JWT_TTL_MINUTES", "60")),
        )

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.artifacts_dir, self.secrets_dir, self.models_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):  # e.g. a read-only or foreign-owned mount
            os.chmod(self.secrets_dir, 0o700)

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_dir / "reports"


class FeatureConfig(BaseModel):
    """Contextual feature extraction (FR-03 / FR-04)."""

    min_history: int = Field(5, ge=0, description="Prior logins needed before a user's baseline is trusted.")
    short_window_hours: float = Field(1.0, gt=0, description="Window for short-term login frequency.")
    long_window_hours: float = Field(24.0, gt=0, description="Window for login frequency and failed-login count.")
    hour_tolerance: int = Field(2, ge=0, le=11, description="+/- hours counted as 'usual' login time.")
    max_categories: int = Field(12, ge=2, description="Max one-hot categories for device / browser.")
    include_categorical: bool = Field(True, description="One-hot encode device / browser in addition to novelty features.")
    hour_density_bandwidth: float = Field(
        1.5, gt=0, le=6, description="Kernel width (hours) of the per-user login-hour density used by the Review level.")
    exclude: List[str] = Field(
        default_factory=list,
        description="Features to leave out, by name or group (group:time, group:failure, group:session, "
                    "group:population, group:ip, group:browser, group:device, group:fanout). For data where a signal is "
                    "unreliable, e.g. synthesised timestamps.")
    population_features: bool = Field(
        False, description="Schema-v3 features: rarity of the login's country and device across all earlier logins. "
                           "They need no personal baseline, so they help where most users have little history (the RBA "
                           "data, configs/rba.json); off by default because they add false alarms on the synthetic "
                           "benchmark, where every user has a long history (docs/EXPERIMENTS.md).")
    device_fanout: bool = Field(
        False, description="Schema-v4 feature device_users_long_window: how many other accounts logged in from the "
                           "same device within long_window_hours. Turn it on only when the device column identifies "
                           "one machine (a hostname or device id, as in the LANL data, configs/lanl.json); with device "
                           "types such as 'mobile' every login shares its device with thousands of accounts.")
    extended_features: bool = Field(
        True, description="Schema-v2 features: IP bursts / password spraying across users, new network, "
                          "circular hour deviation, per-user session-duration z-score (see docs/EXPERIMENTS.md).")

    @model_validator(mode="after")
    def _check_exclude(self):
        from app.features.extractor import expand_exclusions  # late import: the extractor imports this module
        expand_exclusions(self.exclude)
        return self


class IsolationForestConfig(BaseModel):
    n_estimators: int = Field(300, ge=10)
    max_samples: Union[int, float, str] = "auto"
    contamination: Union[float, str] = Field("auto", description="'auto' or a float in (0, 0.5].")
    max_features: float = Field(1.0, gt=0, le=1.0)

    @model_validator(mode="after")
    def _check_contamination(self):
        if isinstance(self.contamination, str) and self.contamination != "auto":
            self.contamination = float(self.contamination)
        if isinstance(self.contamination, float) and not (0 < self.contamination <= 0.5):
            raise ValueError("contamination must be 'auto' or in (0, 0.5]")
        return self


class AutoencoderConfig(BaseModel):
    hidden_layers: List[int] = Field(default_factory=lambda: [32, 16])
    latent_dim: int = Field(6, ge=1)
    activation: str = "relu"
    dropout: float = Field(0.0, ge=0, lt=1)
    l2: float = Field(1e-5, ge=0)
    learning_rate: float = Field(1e-3, gt=0)
    epochs: int = Field(60, ge=1)
    batch_size: int = Field(256, ge=8)
    patience: int = Field(6, ge=1)
    train_on_normal_only: bool = Field(True, description="Drop rows labelled anomalous from AE training when labels exist.")
    error_weighting: Literal["uniform", "standardized"] = Field(
        "standardized", description="standardized: divide each feature's squared error by its mean error on the AE "
                                    "training rows, so inherently noisy features do not dominate the score.")
    noise_std: float = Field(0.0, ge=0, le=1, description="Gaussian input noise during training (denoising AE); 0 = off.")
    device: Literal["auto", "cpu", "gpu"] = Field(
        "auto", description="Where to train. auto: the GPU only for networks large enough to gain from it (about 1M "
                            "weights on an Apple M5 Max; this project's default network has ~3k, where the CPU is ~10x "
                            "faster), otherwise the CPU. gpu needs a GPU-enabled TensorFlow (requirements-gpu.txt). "
                            "Scoring always runs on the CPU.")


class FusionConfig(BaseModel):
    normalization: Literal["minmax", "robust_sigmoid", "log_sigmoid"] = Field(
        "log_sigmoid", description="log_sigmoid chosen from docs/EXPERIMENTS.md: robust to the heavy tail of "
                                   "reconstruction errors (no saturation at 1.0), best hybrid F1.")
    sigmoid_temperature: float = Field(2.0, gt=0, le=10, description="Softness of log_sigmoid (multiplies the IQR).")
    alpha: Optional[float] = Field(None, ge=0, le=1, description="Fixed IF weight. None = tune on validation.")
    alpha_grid_step: float = Field(0.05, gt=0, le=0.5)
    threshold: Optional[float] = Field(None, ge=0, le=1, description="Fixed hybrid threshold. None = tune on validation.")
    threshold_metric: Literal["f1", "f2", "youden"] = "f1"
    alert_rate: Optional[float] = Field(
        None, gt=0, lt=0.5, description="Alert budget: place each model's threshold so it flags this share of validation "
                                       "logins, instead of maximising threshold_metric. alpha is still tuned on labels. "
                                       "Useful when labels are too few for a stable F1 optimum (docs/DATASET_RBA.md).")
    fallback_suspicious_rate: float = Field(
        0.05, gt=0, lt=0.5, description="Used when no labels exist: flag the top X% of validation scores."
    )


def _default_max_samples() -> List[Union[int, float, str]]:
    return ["auto", 1024]


class TuningConfig(BaseModel):
    """Hyperparameter search on the validation split (PRD 6.1 "tune model parameters"). Off by default: it trains
    every candidate, so training takes several times longer. Needs labelled validation rows with both classes."""

    enabled: bool = False
    metric: Literal["pr_auc", "roc_auc"] = Field(
        "pr_auc", description="Validation objective for each detector. PR-AUC suits rare attacks; ROC-AUC is the alternative.")
    if_n_estimators: List[int] = Field(default_factory=lambda: [100, 300], min_length=1)
    if_max_samples: List[Union[int, float, str]] = Field(default_factory=_default_max_samples, min_length=1)
    if_max_features: List[float] = Field(default_factory=lambda: [1.0, 0.5], min_length=1)
    ae_architectures: List[List[int]] = Field(
        default_factory=lambda: [[32, 16, 6], [64, 32, 8], [16, 4]], min_length=1,
        description="Encoder widths, the last one being the latent size; the decoder mirrors it.")
    ae_noise_std: List[float] = Field(default_factory=lambda: [0.0, 0.1], min_length=1)
    trial_epochs: int = Field(30, ge=1, le=500, description="Max epochs per autoencoder candidate; the winner is retrained "
                                                            "with autoencoder.epochs.")
    parallel_workers: int = Field(
        0, ge=0, le=64, description="Autoencoder candidates trained at the same time, each in its own process with its "
                                    "own copy of the data. One small network keeps only ~1 CPU core busy, so parallel "
                                    "candidates use the idle cores. 0 = auto (one per performance core, at most one "
                                    "per candidate); 1 = one after another.")

    @model_validator(mode="after")
    def _check(self):
        for arch in self.ae_architectures:
            if not arch or any(int(w) < 1 for w in arch):
                raise ValueError("each autoencoder architecture needs at least one width >= 1")
        if any(not (0 < f <= 1) for f in self.if_max_features):
            raise ValueError("if_max_features values must be in (0, 1]")
        if any(not (0 <= n <= 1) for n in self.ae_noise_std):
            raise ValueError("ae_noise_std values must be in [0, 1]")
        if any(n < 10 for n in self.if_n_estimators):
            raise ValueError("if_n_estimators values must be >= 10")
        return self


class ReviewConfig(BaseModel):
    """Review level: a lower-severity flag for logins that are normal to the hybrid model but happen
    at an hour the user (almost) never uses. Not an alert; see docs/EXPERIMENTS.md, "Review level"."""

    enabled: bool = True
    target_rate: float = Field(
        0.01, gt=0, lt=0.2,
        description="Share of normal, established training logins whose hour-density surprise would reach the "
                    "Review threshold. Higher catches more off-hours logins but adds more items to review.")


class SplitConfig(BaseModel):
    train: float = Field(0.6, gt=0, lt=1)
    validation: float = Field(0.2, gt=0, lt=1)
    chronological: bool = True

    @model_validator(mode="after")
    def _check(self):
        if self.train + self.validation >= 1:
            raise ValueError("train + validation must be < 1 (the rest is the test split)")
        return self


class TrainingConfig(BaseModel):
    models: Literal["hybrid", "isolation_forest", "autoencoder"] = Field(
        "hybrid", description="What to train: both detectors with score fusion (hybrid), or one detector on its own. "
                              "A single-model version is evaluated and can be activated for detection like a hybrid.")
    random_state: int = 42
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    isolation_forest: IsolationForestConfig = Field(default_factory=IsolationForestConfig)
    autoencoder: AutoencoderConfig = Field(default_factory=AutoencoderConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    tuning: TuningConfig = Field(default_factory=TuningConfig)


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings  # noqa: PLW0603 - process-wide settings singleton
    if _settings is None:
        _settings = Settings.from_env()
        _settings.ensure_dirs()
    return _settings


def reset_settings() -> None:
    """Used by tests after changing environment variables."""
    global _settings  # noqa: PLW0603 - process-wide settings singleton
    _settings = None
