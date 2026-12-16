"""Feature encoding and normalisation (FR-02).

A single fitted ``FeaturePreprocessor`` is saved with each model, so training
and prediction always apply identical transformations. It is fitted on the
training split only (no leakage from validation / test).
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CLIP = 8.0


class FeaturePreprocessor:
    def __init__(self, numeric: List[str], categorical: List[str], max_categories: int = 12):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.max_categories = max_categories
        self._ct: Optional[ColumnTransformer] = None

    def fit(self, features: pd.DataFrame) -> FeaturePreprocessor:
        transformers = [(
            "num",
            Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
            self.numeric,
        )]
        if self.categorical:
            transformers.append((
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                    ("onehot", OneHotEncoder(
                        handle_unknown="infrequent_if_exist", max_categories=self.max_categories,
                        min_frequency=0.005, sparse_output=False,
                    )),
                ]),
                self.categorical,
            ))
        self._ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
        self._ct.fit(features[self.numeric + self.categorical])
        return self

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        if self._ct is None:
            raise RuntimeError("FeaturePreprocessor is not fitted")
        X = self._ct.transform(features[self.numeric + self.categorical]).astype(np.float32)
        # Clip extreme standardised values so a single feature cannot dominate the AE loss.
        np.clip(X, -CLIP, CLIP, out=X)
        return X

    @property
    def output_feature_names(self) -> List[str]:
        return list(self._ct.get_feature_names_out()) if self._ct is not None else []
