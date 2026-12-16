"""Score normalisation, hybrid fusion and threshold selection (FR-07, sections 2.3 & 6.2).

    final = alpha * IF_norm + beta * AE_norm,   beta = 1 - alpha

* Both raw scores are oriented "higher = more abnormal" before normalisation
  (IF: negated ``score_samples``; AE: reconstruction error).
* Normalisers are fitted on the *training* split scores, then applied
  unchanged to validation, test and future data.
* alpha and the decision threshold are chosen on the *validation* split:
  with labels, by maximising the configured metric (F1 by default) on a grid;
  without labels, alpha falls back to 0.5 and the threshold to the
  (1 - fallback_suspicious_rate) quantile of the validation scores.
* The individual models get their own thresholds chosen the same way, so the
  baseline comparison on the test split is fair.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import FusionConfig
from app.evaluation.metrics import f_beta


class ScoreNormalizer:
    """Maps raw anomaly scores to [0, 1] using statistics of the training scores.

    * ``minmax``          clip((x - p0.5) / (p99.9 - p0.5), 0, 1)
    * ``robust_sigmoid``  sigmoid((x - median) / IQR)
    * ``log_sigmoid``     sigmoid((log1p(x - p0.5) - median) / (T * IQR)) on the log scale.
      Reconstruction errors are heavy-tailed: on the raw scale a robust sigmoid saturates at
      1.0 for many abnormal events (ties at the top, threshold pinned at 1.0). The log scale
      plus a temperature ``T`` keeps the ranking of strong anomalies (docs/EXPERIMENTS.md).
    """

    def __init__(self, method: str = "minmax", temperature: float = 2.0):
        self.method = method
        self.temperature = temperature
        self.low = 0.0
        self.high = 1.0
        self.median = 0.0
        self.scale = 1.0
        self.log_median = 0.0
        self.log_scale = 1.0

    def __setstate__(self, state):  # normalisers pickled before log_sigmoid existed
        state.setdefault("temperature", 2.0)
        state.setdefault("log_median", 0.0)
        state.setdefault("log_scale", 1.0)
        self.__dict__.update(state)

    def _log(self, raw: np.ndarray) -> np.ndarray:
        return np.log1p(np.maximum(raw - self.low, 0.0))

    def fit(self, raw: np.ndarray) -> ScoreNormalizer:
        raw = np.asarray(raw, dtype=float)
        if raw.size == 0 or not np.isfinite(raw).all():
            raise ValueError("score normaliser needs a non-empty array of finite training scores")
        # Percentiles instead of strict min / max make the range robust to a single extreme point.
        self.low = float(np.percentile(raw, 0.5))
        self.high = float(np.percentile(raw, 99.9))
        if self.high <= self.low:
            self.high = self.low + 1e-9
        self.median = float(np.median(raw))
        q75, q25 = np.percentile(raw, [75, 25])
        self.scale = float(q75 - q25) or float(np.std(raw)) or 1e-9
        lg = self._log(raw)
        self.log_median = float(np.median(lg))
        l75, l25 = np.percentile(lg, [75, 25])
        self.log_scale = float(l75 - l25) or float(np.std(lg)) or 1e-9
        return self

    def transform(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=float)
        if self.method == "robust_sigmoid":
            z = (raw - self.median) / self.scale
            return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        if self.method == "log_sigmoid":
            z = (self._log(raw) - self.log_median) / (self.temperature * self.log_scale)
            return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        return np.clip((raw - self.low) / (self.high - self.low), 0.0, 1.0)

    def to_dict(self) -> Dict[str, Any]:
        return {"method": self.method, "low": self.low, "high": self.high, "median": self.median, "scale": self.scale,
                "log_median": self.log_median, "log_scale": self.log_scale, "temperature": self.temperature}


def fuse(if_norm: np.ndarray, ae_norm: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * np.asarray(if_norm) + (1.0 - alpha) * np.asarray(ae_norm)


def _objective(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, tn: np.ndarray, metric: str) -> np.ndarray:
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) > 0)
    if metric == "youden":
        fpr = np.divide(fp, fp + tn, out=np.zeros_like(fp, dtype=float), where=(fp + tn) > 0)
        return recall - fpr
    beta = 2.0 if metric == "f2" else 1.0
    return np.array([f_beta(p, r, beta) for p, r in zip(precision, recall)])


def best_threshold(scores: np.ndarray, y: np.ndarray, metric: str = "f1") -> Tuple[float, float]:
    """Threshold maximising ``metric`` on labelled data. Prediction rule: score >= threshold.

    Every distinct score is a candidate; ties prefer the higher threshold (fewer alerts).
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y).astype(int)
    if scores.size == 0 or scores.shape != y.shape:
        raise ValueError("best_threshold needs equally long, non-empty score and label arrays")
    order = np.argsort(-scores, kind="mergesort")
    s_sorted, y_sorted = scores[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    # Only evaluate at the last index of each run of equal scores.
    last_of_run = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    tp, fp, cand = tp[last_of_run], fp[last_of_run], s_sorted[last_of_run]
    P, N = y.sum(), len(y) - y.sum()
    fn, tn = P - tp, N - fp
    obj = _objective(tp.astype(float), fp.astype(float), fn.astype(float), tn.astype(float), metric)
    best = int(np.argmax(obj))  # first max = highest threshold among ties
    return float(cand[best]), float(obj[best])


def quantile_threshold(scores: np.ndarray, rate: float) -> float:
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        raise ValueError("quantile_threshold needs at least one score")
    return float(np.quantile(scores, 1.0 - rate))


MODES = ("hybrid", "isolation_forest", "autoencoder")


class HybridFusion:
    """Holds the fitted normalisers, alpha and thresholds; persisted with the model.

    ``mode`` is "hybrid" (both detectors, final = alpha * IF + (1 - alpha) * AE), or a single detector
    ("isolation_forest" / "autoencoder"), where the final score is that detector's normalised score and the other
    detector's score and threshold are absent (None), never filled with made-up values.
    """

    def __init__(self, config: FusionConfig, mode: str = "hybrid"):
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r} (expected one of {', '.join(MODES)})")
        self.mode = mode
        self.config = config
        temp = getattr(config, "sigmoid_temperature", 2.0)
        self.if_norm = ScoreNormalizer(config.normalization, temp)
        self.ae_norm = ScoreNormalizer(config.normalization, temp)
        self.alpha = 0.5
        self.threshold = 0.5
        self.if_threshold: Optional[float] = 0.5
        self.ae_threshold: Optional[float] = 0.5
        self.selection: Dict[str, Any] = {}
        self.alpha_grid: List[Dict[str, float]] = []

    def __setstate__(self, state):  # fusions pickled before single-model modes existed are hybrids
        state.setdefault("mode", "hybrid")
        self.__dict__.update(state)

    @property
    def uses_if(self) -> bool:
        return self.mode in ("hybrid", "isolation_forest")

    @property
    def uses_ae(self) -> bool:
        return self.mode in ("hybrid", "autoencoder")

    def fit_normalizers(self, if_raw_train: Optional[np.ndarray], ae_raw_train: Optional[np.ndarray]) -> HybridFusion:
        if self.uses_if:
            self.if_norm.fit(_require(if_raw_train, "Isolation Forest"))
        if self.uses_ae:
            self.ae_norm.fit(_require(ae_raw_train, "autoencoder"))
        return self

    def normalize(self, if_raw: Optional[np.ndarray], ae_raw: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if_n = self.if_norm.transform(_require(if_raw, "Isolation Forest")) if self.uses_if else None
        ae_n = self.ae_norm.transform(_require(ae_raw, "autoencoder")) if self.uses_ae else None
        return if_n, ae_n

    def _calibrate_single(self, s: np.ndarray, y_val: Optional[np.ndarray], labelled: bool) -> None:
        """One detector: its normalised score is the final score; pick its threshold by the same rules as the hybrid."""
        cfg = self.config
        metric, rate = cfg.threshold_metric, getattr(cfg, "alert_rate", None)
        self.alpha = 1.0 if self.mode == "isolation_forest" else 0.0
        self.alpha_grid = []
        name = "Isolation Forest" if self.mode == "isolation_forest" else "autoencoder"
        if labelled and rate is None:
            thr, obj = best_threshold(s, np.asarray(y_val).astype(int), metric)
            self.selection = {"strategy": f"{name} only: threshold maximises {metric} on labelled validation split",
                              "validation_objective": {self.mode: round(obj, 4)}}
        else:
            r = rate if rate is not None else cfg.fallback_suspicious_rate
            thr = quantile_threshold(s, r)
            why = "alert budget" if rate is not None else "no validation labels"
            self.selection = {"strategy": f"{name} only: threshold = top {r:.1%} of validation scores ({why})"}
            if rate is not None:
                self.selection["alert_rate"] = rate
        self.threshold = thr if cfg.threshold is None else float(cfg.threshold)
        if self.mode == "isolation_forest":
            self.if_threshold, self.ae_threshold = thr, None
        else:
            self.if_threshold, self.ae_threshold = None, thr

    def calibrate(self, if_val: Optional[np.ndarray], ae_val: Optional[np.ndarray], y_val: Optional[np.ndarray]) -> HybridFusion:
        """Pick alpha and thresholds on the validation split (normalised scores)."""
        cfg = self.config
        labelled = y_val is not None and len(y_val) > 0 and 0 < int(np.sum(y_val)) < len(y_val)
        metric = cfg.threshold_metric
        if self.mode != "hybrid":
            present = if_val if self.mode == "isolation_forest" else ae_val
            self._calibrate_single(_require(present, self.mode), y_val, labelled)
            if cfg.threshold is not None:
                self.selection["threshold_override"] = cfg.threshold
            return self
        if_val, ae_val = _require(if_val, "Isolation Forest"), _require(ae_val, "autoencoder")
        if labelled:
            y_val = np.asarray(y_val).astype(int)
            self.if_threshold, if_obj = best_threshold(if_val, y_val, metric)
            self.ae_threshold, ae_obj = best_threshold(ae_val, y_val, metric)
            if cfg.alpha is not None:
                alphas = [cfg.alpha]
            else:
                steps = int(round(1.0 / cfg.alpha_grid_step))
                alphas = [round(i * cfg.alpha_grid_step, 4) for i in range(steps + 1)]
            self.alpha_grid = []
            for a in alphas:
                thr, obj = best_threshold(fuse(if_val, ae_val, a), y_val, metric)
                self.alpha_grid.append({"alpha": a, "threshold": round(thr, 6), metric: round(obj, 6)})
            best = max(self.alpha_grid, key=lambda r: (r[metric], -abs(r["alpha"] - 0.5)))
            self.alpha = float(best["alpha"])
            self.threshold = float(best["threshold"]) if cfg.threshold is None else float(cfg.threshold)
            self.selection = {
                "strategy": f"maximise {metric} on labelled validation split",
                "validation_objective": {"isolation_forest": round(if_obj, 4), "autoencoder": round(ae_obj, 4), "hybrid": best[metric]},
            }
            rate = getattr(cfg, "alert_rate", None)
            if rate is not None:  # alert budget: same rule for every model, alpha stays label-tuned
                self.if_threshold = quantile_threshold(if_val, rate)
                self.ae_threshold = quantile_threshold(ae_val, rate)
                if cfg.threshold is None:
                    self.threshold = quantile_threshold(fuse(if_val, ae_val, self.alpha), rate)
                self.selection["strategy"] = (f"alpha maximises {metric} on the labelled validation split; thresholds flag "
                                              f"the top {rate:.1%} of validation scores (alert budget)")
                self.selection["alert_rate"] = rate
        else:
            rate = getattr(cfg, "alert_rate", None) or cfg.fallback_suspicious_rate
            self.alpha = 0.5 if cfg.alpha is None else float(cfg.alpha)
            self.if_threshold = quantile_threshold(if_val, rate)
            self.ae_threshold = quantile_threshold(ae_val, rate)
            fused = fuse(if_val, ae_val, self.alpha)
            self.threshold = quantile_threshold(fused, rate) if cfg.threshold is None else float(cfg.threshold)
            self.alpha_grid = []
            self.selection = {
                "strategy": f"no validation labels: alpha={self.alpha}, thresholds = top {rate:.1%} of validation scores",
            }
        if cfg.threshold is not None:
            self.selection["threshold_override"] = cfg.threshold
        return self

    def score(self, if_raw: Optional[np.ndarray], ae_raw: Optional[np.ndarray], alpha: Optional[float] = None) -> Dict[str, Optional[np.ndarray]]:
        if alpha is not None and self.mode != "hybrid":
            raise ValueError("a single-model version has no fusion weight to override")
        if_n, ae_n = self.normalize(if_raw, ae_raw)
        if self.mode == "isolation_forest":
            final = if_n
        elif self.mode == "autoencoder":
            final = ae_n
        else:
            final = fuse(_require(if_n, "IF"), _require(ae_n, "AE"), self.alpha if alpha is None else alpha)
        return {"if_score": if_n, "ae_score": ae_n, "hybrid_score": final}

    def to_dict(self) -> Dict[str, Any]:
        formula = {"hybrid": "final = alpha * IF_norm + (1 - alpha) * AE_norm",
                   "isolation_forest": "final = IF_norm (Isolation Forest only)",
                   "autoencoder": "final = AE_norm (autoencoder only)"}[self.mode]
        norm = {}
        if self.uses_if:
            norm["isolation_forest"] = self.if_norm.to_dict()
        if self.uses_ae:
            norm["autoencoder"] = self.ae_norm.to_dict()
        return {
            "mode": self.mode,
            "formula": formula,
            "alpha": self.alpha,
            "beta": round(1 - self.alpha, 6),
            "threshold": self.threshold,
            "if_threshold": self.if_threshold,
            "ae_threshold": self.ae_threshold,
            "normalization": norm,
            "selection": self.selection,
            "alpha_grid": self.alpha_grid,
        }


def _require(a: Optional[np.ndarray], what: str) -> np.ndarray:
    if a is None:
        raise ValueError(f"{what} scores are required in this mode")
    return a
