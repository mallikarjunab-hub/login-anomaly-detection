"""Review level: lower-severity flag for logins at an hour the user (almost) never uses."""
import io
import sqlite3

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import FeatureConfig
from app.features.extractor import ContextFeatureExtractor, hour_density_surprise
from tests.conftest import API_KEY, FAST_CONFIG

H = {"X-API-Key": API_KEY}


def test_hour_surprise_grows_with_distance():
    hist = np.zeros(24)
    hist[9] = 40                                    # always logs in around 09:00
    usual = hour_density_surprise(hist, 40, 9.5)
    near = hour_density_surprise(hist, 40, 11.5)
    far = hour_density_surprise(hist, 40, 21.5)
    assert usual < near < far


def test_extractor_emits_signal_only_for_established_users():
    rows = [("u1", f"2026-01-{d + 1:02d} 09:00") for d in range(8)] + [("u1", "2026-01-10 21:00"), ("u2", "2026-01-10 03:00")]
    df = pd.DataFrame(rows, columns=["user_token", "ts"])
    df["ts"] = pd.to_datetime(df["ts"])
    f = ContextFeatureExtractor(FeatureConfig(min_history=5), []).transform(df)
    assert "hour_density_surprise" not in ContextFeatureExtractor(FeatureConfig(), []).feature_names  # not a model input
    s = f["hour_density_surprise"].to_numpy()
    assert s[0] == 0.0 and s[-1] == 0.0             # no baseline yet
    assert s[8] > s[7] > 0                           # 21:00 after a 09:00 habit is surprising



@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def run(client, small_dataset):
    csv = small_dataset.to_csv(index=False).encode()
    ds = client.post("/api/datasets", headers=H, files={"file": ("review.csv", io.BytesIO(csv), "text/csv")}).json()["dataset"]
    cfg = {**FAST_CONFIG, "review": {"target_rate": 0.02}}
    return client.post("/api/models/train", headers=H, json={"dataset_id": ds["id"], "config": cfg}).json()


def test_review_is_separate_from_alerts(client, run):
    rid = run["training_run_id"]
    review = run["model"]["summary"]["review"]
    assert review["enabled"] and review["threshold"] > 0
    items = client.get(f"/api/detections/{rid}/results", headers=H, params={"classification": "review", "limit": 1000}).json()
    assert items["total"] > 0
    for it in items["items"]:
        assert it["classification"] == "review" and it["final_anomaly_score"] < run["model"]["summary"]["threshold"]
        assert it["history_status"] == "established" and it["hour_surprise"] >= review["threshold"]
        assert "usual pattern" in it["reasons"][0] and it["note"]
    susp = client.get(f"/api/detections/{rid}/results", headers=H, params={"classification": "suspicious", "limit": 1000}).json()
    assert all(i["classification"] == "suspicious" for i in susp["items"])
    ov = client.get(f"/api/detections/{rid}/dashboard", headers=H).json()["overview"]
    assert ov["review"] == items["total"] and ov["suspicious"] == susp["total"]
    csv = client.get(f"/api/detections/{rid}/export.csv", headers=H, params={"classification": "review"}).text
    assert len(csv.strip().splitlines()) == items["total"] + 1


def test_review_metrics_in_evaluation(run):
    from app.services.runs import get_model
    md = get_model(run["model"]["version"])
    test = run["model"]["summary"]["comparison_test"]
    assert test  # labelled data: the test split is evaluated
    from app.services.runs import get_run
    ev = get_run(run["training_run_id"])["metrics"]["test"]["review_level"]
    assert ev["hybrid_or_review_recall"] >= ev["hybrid_recall"]
    assert ev["flagged"] == ev["abnormal_in_review"] + ev["normal_in_review"]
    assert md["summary"]["review"]["target_rate"] == 0.02


def test_migration_adds_review_columns(tmp_path, monkeypatch):
    """A database created before the Review level gets the new columns on start-up."""
    from app.config import reset_settings
    from app.core import db
    old = tmp_path / "old.db"
    conn = sqlite3.connect(old)
    conn.executescript("""
        CREATE TABLE detection_runs (id INTEGER PRIMARY KEY, created_at TEXT, dataset_id INTEGER, model_version TEXT,
            kind TEXT, alpha REAL, threshold REAL, n_records INTEGER, n_suspicious INTEGER, metrics TEXT);
        CREATE TABLE detection_results (run_id INTEGER, record_id INTEGER, split TEXT, history_status TEXT, if_raw REAL,
            if_score REAL, if_pred INTEGER, ae_error REAL, ae_score REAL, ae_pred INTEGER, hybrid_score REAL,
            is_suspicious INTEGER, reasons TEXT, PRIMARY KEY (run_id, record_id));
        INSERT INTO detection_runs VALUES (1, 'x', 1, 'v', 'detection', 0.1, 0.9, 10, 1, NULL);
    """)
    conn.commit()
    conn.close()
    monkeypatch.setenv("LAD_DB_PATH", str(old))
    reset_settings()
    try:
        db.init_db()
        with db.session() as c:
            assert c.execute("SELECT n_review FROM detection_runs WHERE id = 1").fetchone()[0] == 0
            cols = {r[1] for r in c.execute("PRAGMA table_info(detection_results)")}
        assert {"is_review", "hour_surprise"} <= cols
    finally:
        monkeypatch.delenv("LAD_DB_PATH")
        reset_settings()
