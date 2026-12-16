"""Shared scoring logic used by both training and detection (Layer 3 + 4)."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from app.ml.artifacts import ModelBundle
from app.pipeline.explain import contextual_reasons, top_reconstruction_features


def score_features(
    bundle: ModelBundle,
    feats: pd.DataFrame,
    alpha: Optional[float] = None,
    threshold: Optional[float] = None,
    explain: bool = True,
) -> pd.DataFrame:
    """Run the version's detector(s) + fusion on extracted features and classify every event.

    A detector the version was not trained with yields empty (None) score and prediction columns.
    """
    X = bundle.preprocessor.transform(feats)
    s = bundle.score(X, alpha)
    thr = bundle.fusion.threshold if threshold is None else threshold
    n = len(feats)

    def col(values: Optional[np.ndarray]) -> Any:
        return values if values is not None else np.full(n, None, dtype=object)

    def pred(score: Optional[np.ndarray], t: Optional[float]) -> Any:
        return (score >= t).astype(int) if score is not None and t is not None else np.full(n, None, dtype=object)

    res = pd.DataFrame({
        "history_status": feats["history_status"].to_numpy(),
        "if_raw": col(s["if_raw"]),
        "if_score": col(s["if_score"]),
        "if_pred": pred(s["if_score"], bundle.fusion.if_threshold),
        "if_native_pred": col(s["if_native_pred"]),
        "ae_error": col(s["ae_error"]),
        "ae_score": col(s["ae_score"]),
        "ae_pred": pred(s["ae_score"], bundle.fusion.ae_threshold),
        "hybrid_score": s["hybrid_score"],
    }, index=feats.index)
    res["is_suspicious"] = (res["hybrid_score"] >= thr).astype(int)
    res["hour_surprise"] = feats["hour_density_surprise"].to_numpy() if "hour_density_surprise" in feats else 0.0
    review_thr = review_threshold(bundle)
    if review_thr is not None:
        res["is_review"] = ((res["is_suspicious"] == 0) & (res["history_status"] == "established")
                            & (res["hour_surprise"] >= review_thr)).astype(int)
    else:
        res["is_review"] = 0
    res["classification"] = np.select([res["is_suspicious"] == 1, res["is_review"] == 1], ["suspicious", "review"], "normal")

    if explain:
        signals = contextual_reasons(feats)
        reasons = [{"signals": sig} for sig in signals]
        for pos in np.flatnonzero(res["is_review"].to_numpy()):
            reasons[pos]["review"] = REVIEW_REASON
        flagged = np.flatnonzero(res["is_suspicious"].to_numpy())
        if len(flagged) and bundle.autoencoder is not None:
            errs = bundle.autoencoder.feature_errors(X[flagged])
            tops = top_reconstruction_features(errs, bundle.preprocessor.output_feature_names)
            for pos, top in zip(flagged, tops):
                reasons[pos]["ae_top_features"] = top
        res["reasons"] = [json.dumps(r) for r in reasons]
    else:
        res["reasons"] = None
    return res


REVIEW_REASON = ("login hour far outside this user's usual pattern; the model scored the login below the alert "
                 "threshold (Review level: lower severity, not an alert)")


def review_threshold(bundle: ModelBundle) -> Optional[float]:
    """Hour-surprise threshold of the Review level, or None when the model predates it or it is disabled."""
    review = (bundle.metadata or {}).get("review") or {}
    return review.get("threshold") if review.get("enabled") else None


def fit_review_threshold(feats: pd.DataFrame, fit_mask: np.ndarray, labels: np.ndarray, cfg) -> Dict[str, Any]:
    """Pick the Review threshold on training rows: the (1 - target_rate) quantile of hour surprise over
    established logins that are labelled normal (or all of them, when the data has no labels)."""
    out: Dict[str, Any] = {"enabled": bool(cfg.review.enabled), "target_rate": cfg.review.target_rate,
                           "bandwidth_hours": cfg.features.hour_density_bandwidth, "threshold": None}
    if not cfg.review.enabled or "hour_density_surprise" not in feats:
        out["enabled"] = False
        return out
    m = fit_mask & (feats["history_status"].to_numpy() == "established")
    known = ~np.isnan(labels)
    if (m & known).any():
        m = m & (~known | (labels == 0))
    values = feats["hour_density_surprise"].to_numpy()[m]
    if len(values) < 50:
        out["enabled"] = False
        out["note"] = "too few established training logins to calibrate the Review level"
        return out
    out["threshold"] = float(np.quantile(values, 1.0 - cfg.review.target_rate))
    out["fitted_on_rows"] = int(m.sum())
    return out


def summarize_predictions(res: pd.DataFrame) -> Dict[str, Any]:
    n = len(res)
    k = int(res["is_suspicious"].sum())
    r = int(res["is_review"].sum()) if "is_review" in res else 0
    return {"n_records": n, "n_suspicious": k, "suspicious_pct": round(100.0 * k / n, 3) if n else 0.0,
            "n_review": r, "review_pct": round(100.0 * r / n, 3) if n else 0.0}
