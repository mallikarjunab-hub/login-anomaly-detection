"""Training configuration validation, Review-level helpers, explanations, job bookkeeping and DB helpers."""
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from app.config import TrainingConfig
from app.core import db
from app.features.extractor import hour_density_surprise
from app.pipeline.core import fit_review_threshold, review_threshold, summarize_predictions
from app.pipeline.explain import contextual_reasons
from app.services import jobs
from app.services.analytics import _classification


class TestTrainingConfig:
    def test_defaults_are_valid(self):
        cfg = TrainingConfig()
        assert cfg.review.enabled and cfg.review.target_rate == 0.01
        assert cfg.split.train + cfg.split.validation < 1

    @pytest.mark.parametrize("patch", [
        {"split": {"train": 0.8, "validation": 0.2}},
        {"isolation_forest": {"contamination": 0.9}},
        {"isolation_forest": {"contamination": "lots"}},
        {"isolation_forest": {"n_estimators": 1}},
        {"autoencoder": {"epochs": 0}},
        {"fusion": {"alpha": 1.5}},
        {"fusion": {"normalization": "zscore"}},
        {"review": {"target_rate": 0.5}},
        {"features": {"hour_density_bandwidth": 0}},
    ])
    def test_rejects_invalid(self, patch):
        with pytest.raises(ValidationError):
            TrainingConfig.model_validate(patch)

    def test_contamination_string_number_is_coerced(self):
        assert TrainingConfig.model_validate({"isolation_forest": {"contamination": "0.1"}}).isolation_forest.contamination == 0.1


class TestHourDensitySurprise:
    def test_wraps_around_midnight(self):
        hist = np.zeros(24)
        hist[23] = 20
        # 00:30 is 1h from 23:30, so it must be far less surprising than 12:30
        assert hour_density_surprise(hist, 20, 0.5) < hour_density_surprise(hist, 20, 12.5)
        assert hour_density_surprise(hist, 20, 0.5) == pytest.approx(hour_density_surprise(hist, 20, 22.5))

    def test_more_history_makes_rare_hours_more_surprising(self):
        a, b = np.zeros(24), np.zeros(24)
        a[9], b[9] = 5, 50
        assert hour_density_surprise(b, 50, 3.0) > hour_density_surprise(a, 5, 3.0)


class _Cfg:
    def __init__(self, enabled=True, rate=0.1):
        self.review = type("R", (), {"enabled": enabled, "target_rate": rate})()
        self.features = type("F", (), {"hour_density_bandwidth": 1.5})()


class TestReviewThreshold:
    def _feats(self, n=200):
        rng = np.random.default_rng(0)
        return pd.DataFrame({"hour_density_surprise": rng.random(n) * 5,
                             "history_status": ["established"] * (n - 20) + ["insufficient"] * 20})

    def test_quantile_on_normal_established_rows(self):
        f = self._feats()
        labels = np.zeros(len(f))
        labels[:10] = 1
        f.loc[:9, "hour_density_surprise"] = 100.0  # abnormal rows must not move the threshold
        out = fit_review_threshold(f, np.ones(len(f), bool), labels, _Cfg(rate=0.1))
        assert out["enabled"] and out["threshold"] < 6
        assert out["fitted_on_rows"] == 170

    def test_disabled_or_too_few_rows(self):
        f = self._feats(60)
        assert not fit_review_threshold(f, np.ones(60, bool), np.full(60, np.nan), _Cfg(enabled=False))["enabled"]
        out = fit_review_threshold(f, np.ones(60, bool), np.full(60, np.nan), _Cfg())
        assert not out["enabled"] and "too few" in out["note"]

    def test_review_threshold_reads_bundle_metadata(self):
        b = type("B", (), {})()
        b.metadata = None
        assert review_threshold(b) is None
        b.metadata = {"review": {"enabled": True, "threshold": 4.2}}
        assert review_threshold(b) == 4.2
        b.metadata = {"review": {"enabled": False, "threshold": 4.2}}
        assert review_threshold(b) is None

    def test_summarize_predictions(self):
        res = pd.DataFrame({"is_suspicious": [1, 0, 0, 0], "is_review": [0, 1, 0, 0]})
        s = summarize_predictions(res)
        assert s == {"n_records": 4, "n_suspicious": 1, "suspicious_pct": 25.0, "n_review": 1, "review_pct": 25.0}
        assert summarize_predictions(res.iloc[:0])["suspicious_pct"] == 0.0


def test_classification_order():
    assert _classification({"is_suspicious": 1, "is_review": 1}) == "suspicious"
    assert _classification({"is_suspicious": 0, "is_review": 1}) == "review"
    assert _classification({"is_suspicious": 0, "is_review": 0}) == "normal"


def test_contextual_reasons_describe_behaviour():
    rows = pd.DataFrame([
        {"history_status": "insufficient", "prior_logins": 2},
        {"country_new": 1.0, "device_new": 1.0, "is_failed": 1.0, "location_change_speed": 0.5},
        {},
    ])
    r = contextual_reasons(rows)
    assert "limited history" in r[0][0]
    assert any("first login from this country" in x for x in r[1])
    assert any("1.0h after previous login" in x for x in r[1])
    assert r[2] == []


class TestJobs:
    def test_update_rejects_unknown_columns(self):
        # column names are interpolated into SQL, so anything outside the whitelist must be refused
        with pytest.raises(ValueError):
            jobs._update("x", **{"status = 'x'; DROP TABLE jobs; --": 1})

    def test_progress_stages(self, monkeypatch):
        calls = []
        monkeypatch.setattr(jobs, "_update", lambda job_id, **kw: calls.append(kw))
        p = jobs.Progress("j1")
        p("one")
        p.detail("epoch 1")
        p("two", "d")
        p.finish(False)
        assert [s["status"] for s in p.stages] == ["done", "failed"]
        assert p.stages[0]["detail"] == "epoch 1" and p.stages[0]["finished_at"]
        assert len(calls) == 3


def test_row_helpers_skip_none_and_decode_json():
    assert db.row_to_dict(None) is None
    with db.session() as conn:
        rows = conn.execute("SELECT '{\"a\": 1}' AS j, 2 AS n").fetchall()
    assert db.rows_to_dicts(rows, ("j",)) == [{"j": {"a": 1}, "n": 2}]
