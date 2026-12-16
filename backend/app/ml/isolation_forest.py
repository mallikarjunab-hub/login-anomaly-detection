"""Isolation Forest detector (FR-05)."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.ensemble import IsolationForest

from app.config import IsolationForestConfig


class IsolationForestDetector:
    def __init__(self, config: IsolationForestConfig, random_state: int = 42):
        self.config = config
        self.model = IsolationForest(
            n_estimators=config.n_estimators,
            max_samples=config.max_samples,
            contamination=config.contamination,
            max_features=config.max_features,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, X: np.ndarray) -> IsolationForestDetector:
        self.model.fit(X)
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Raw score oriented so that HIGHER = MORE abnormal (negated sklearn score_samples)."""
        return -self.model.score_samples(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """sklearn's own decision using the configured contamination: 1 = anomaly, 0 = normal."""
        return (self.model.predict(X) == -1).astype(int)

    def describe(self) -> Dict[str, Any]:
        return {
            "algorithm": "sklearn.ensemble.IsolationForest",
            "n_estimators": self.config.n_estimators,
            "max_samples": self.config.max_samples,
            "max_samples_effective": int(self.model.max_samples_),
            "contamination": self.config.contamination,
            "max_features": self.config.max_features,
            "score_orientation": "raw = -score_samples(x); higher means more abnormal",
        }
