"""Metrics, score normalisation, thresholds and fusion edge cases (app/evaluation/metrics.py, app/ml/fusion.py)."""
import numpy as np
import pytest

from app.config import FusionConfig, IsolationForestConfig
from app.evaluation.metrics import classification_metrics, confusion, f_beta
from app.ml.fusion import HybridFusion, ScoreNormalizer, best_threshold, fuse, quantile_threshold
from app.ml.isolation_forest import IsolationForestDetector


class TestMetrics:
    def test_confusion_counts(self):
        c = confusion(np.array([1, 1, 0, 0, 1]), np.array([1, 0, 0, 1, 1]))
        assert c == {"tp": 2, "fp": 1, "tn": 1, "fn": 1}

    def test_known_values(self):
        m = classification_metrics(np.array([1, 1, 0, 0, 1]), np.array([1, 0, 0, 1, 1]), np.array([.9, .2, .1, .8, .7]))
        assert m["precision"] == pytest.approx(2 / 3, abs=1e-4)
        assert m["recall"] == pytest.approx(2 / 3, abs=1e-4)
        assert m["f1"] == pytest.approx(2 / 3, abs=1e-4)
        assert m["false_positive_rate"] == 0.5
        assert m["accuracy"] == 0.6
        assert 0 <= m["roc_auc"] <= 1 and 0 <= m["pr_auc"] <= 1

    def test_empty_and_single_class_do_not_divide_by_zero(self):
        m = classification_metrics(np.array([]), np.array([]), np.array([]))
        assert m["f1"] == 0.0 and m["accuracy"] == 0.0 and m["roc_auc"] is None
        m = classification_metrics(np.zeros(5), np.zeros(5), np.linspace(0, 1, 5))
        assert m["roc_auc"] is None and m["false_positive_rate"] == 0.0

    @pytest.mark.parametrize("p, r, beta, expected", [(0.5, 0.5, 1, 0.5), (0, 0, 1, 0.0), (1, 0.5, 2, 0.5556)])
    def test_f_beta(self, p, r, beta, expected):
        assert f_beta(p, r, beta) == pytest.approx(expected, abs=1e-4)


class TestScoreNormalizer:
    @pytest.mark.parametrize("method", ["minmax", "robust_sigmoid", "log_sigmoid"])
    def test_output_in_unit_interval_and_monotonic(self, method):
        rng = np.random.default_rng(0)
        train = rng.lognormal(size=500)
        n = ScoreNormalizer(method).fit(train)
        x = np.sort(np.r_[train, -5.0, 1e6])
        y = n.transform(x)
        assert ((y >= 0) & (y <= 1)).all()
        assert (np.diff(y) >= -1e-12).all()

    @pytest.mark.parametrize("method", ["minmax", "robust_sigmoid", "log_sigmoid"])
    def test_constant_training_scores_do_not_crash(self, method):
        y = ScoreNormalizer(method).fit(np.ones(10)).transform(np.array([0.0, 1.0, 2.0]))
        assert np.isfinite(y).all()

    @pytest.mark.parametrize("bad", [np.array([]), np.array([1.0, np.nan]), np.array([1.0, np.inf])])
    def test_rejects_empty_or_non_finite_training_scores(self, bad):
        # regression: empty -> IndexError deep in numpy; NaN -> every later score became NaN
        with pytest.raises(ValueError):
            ScoreNormalizer("log_sigmoid").fit(bad)

    def test_old_pickles_get_new_attributes(self):
        n = ScoreNormalizer.__new__(ScoreNormalizer)
        n.__setstate__({"method": "minmax", "low": 0.0, "high": 1.0, "median": 0.5, "scale": 1.0})
        assert n.temperature == 2.0 and n.log_scale == 1.0


class TestThresholds:
    def test_best_threshold_separable(self):
        thr, f1 = best_threshold(np.array([.1, .2, .3, .8, .9]), np.array([0, 0, 0, 1, 1]))
        assert thr == 0.8 and f1 == 1.0

    def test_equal_scores_are_one_candidate(self):
        # a threshold can never split tied scores: [.5, .5] are flagged together or not at all
        thr, f1 = best_threshold(np.array([.5, .5, .9]), np.array([0, 1, 1]))
        assert (thr, round(f1, 4)) == (0.5, 0.8)

    def test_objective_ties_prefer_higher_threshold(self):
        # cutting at .9 (1 alert) or at .2 (4 alerts) both give F1 = 2/3: choose fewer alerts
        thr, f1 = best_threshold(np.array([.9, .6, .5, .2]), np.array([1, 0, 0, 1]))
        assert thr == 0.9 and f1 == pytest.approx(2 / 3)

    def test_best_threshold_rejects_bad_input(self):
        with pytest.raises(ValueError):
            best_threshold(np.array([]), np.array([]))
        with pytest.raises(ValueError):
            best_threshold(np.array([.1, .2]), np.array([1]))

    def test_youden_and_f2(self):
        s, y = np.array([.1, .4, .6, .9]), np.array([0, 1, 0, 1])
        for metric in ("youden", "f2"):
            thr, obj = best_threshold(s, y, metric)
            assert thr in s and np.isfinite(obj)

    def test_quantile_threshold(self):
        assert quantile_threshold(np.arange(101), 0.05) == pytest.approx(95.0)
        with pytest.raises(ValueError):
            quantile_threshold(np.array([]), 0.05)


class TestHybridFusion:
    def _fitted(self, **cfg):
        rng = np.random.default_rng(1)
        f = HybridFusion(FusionConfig(**cfg))
        f.fit_normalizers(rng.random(200), rng.random(200))
        return f, rng

    def test_fuse_is_convex_combination(self):
        assert fuse(np.array([1.0]), np.array([0.0]), 0.3)[0] == pytest.approx(0.3)

    def test_labelled_calibration_picks_alpha_from_grid(self):
        f, rng = self._fitted(alpha_grid_step=0.25)
        y = (rng.random(300) < 0.1).astype(int)
        if_v = np.clip(rng.random(300) * 0.5 + y * 0.5, 0, 1)
        ae_v = rng.random(300)
        f.calibrate(if_v, ae_v, y)
        assert f.alpha in (0.0, 0.25, 0.5, 0.75, 1.0)
        assert len(f.alpha_grid) == 5
        assert f.alpha >= 0.5  # the informative IF score should win
        assert f.selection["strategy"].startswith("maximise f1")

    def test_unlabelled_or_single_class_falls_back_to_rate(self):
        f, rng = self._fitted(fallback_suspicious_rate=0.1)
        if_v, ae_v = rng.random(100), rng.random(100)
        f.calibrate(if_v, ae_v, np.zeros(100))
        assert f.alpha == 0.5 and "no validation labels" in f.selection["strategy"]
        assert (fuse(if_v, ae_v, 0.5) >= f.threshold).mean() == pytest.approx(0.1, abs=0.02)

    def test_alert_budget_sets_every_threshold_by_rate_but_tunes_alpha_on_labels(self):
        f, rng = self._fitted(alpha_grid_step=0.25, alert_rate=0.05)
        y = (rng.random(2000) < 0.02).astype(int)
        if_v = np.clip(rng.random(2000) * 0.5 + y * 0.5, 0, 1)
        ae_v = rng.random(2000)
        f.calibrate(if_v, ae_v, y)
        assert f.alpha >= 0.5 and f.selection["alert_rate"] == 0.05 and "alert budget" in f.selection["strategy"]
        for scores, thr in ((if_v, f.if_threshold), (ae_v, f.ae_threshold), (fuse(if_v, ae_v, f.alpha), f.threshold)):
            assert (scores >= thr).mean() == pytest.approx(0.05, abs=0.01)

    def test_alert_budget_replaces_fallback_rate_without_labels(self):
        f, rng = self._fitted(alert_rate=0.2, fallback_suspicious_rate=0.01)
        if_v, ae_v = rng.random(500), rng.random(500)
        f.calibrate(if_v, ae_v, None)
        assert (fuse(if_v, ae_v, 0.5) >= f.threshold).mean() == pytest.approx(0.2, abs=0.02)

    @pytest.mark.parametrize("bad", [0, 0.5, -0.1])
    def test_alert_budget_range(self, bad):
        with pytest.raises(ValueError):
            FusionConfig(alert_rate=bad)

    def test_fixed_threshold_override_is_recorded(self):
        f, rng = self._fitted(threshold=0.7, alpha=0.4)
        f.calibrate(rng.random(50), rng.random(50), None)
        assert f.threshold == 0.7 and f.alpha == 0.4
        assert f.selection["threshold_override"] == 0.7

    def test_to_dict_round_numbers(self):
        f, _ = self._fitted()
        d = f.to_dict()
        assert d["beta"] == pytest.approx(1 - d["alpha"])
        assert set(d["normalization"]) == {"isolation_forest", "autoencoder"}


def test_isolation_forest_orientation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4))
    det = IsolationForestDetector(IsolationForestConfig(n_estimators=50)).fit(X)
    s = det.anomaly_score(np.vstack([np.zeros(4), np.full(4, 8.0)]))
    assert s[1] > s[0], "higher score must mean more abnormal"
