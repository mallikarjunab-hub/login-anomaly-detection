"""Training each detector on its own, training logs, and model hand-over (export / import zip)."""
import io
import json
import sqlite3
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import FusionConfig
from app.ml.fusion import HybridFusion
from tests.conftest import API_KEY, FAST_CONFIG

H = {"X-API-Key": API_KEY}


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def env(client):
    train = client.post("/api/datasets/sample", headers=H, json={"n_users": 30, "days": 30, "seed": 21, "name": "modes-train"})
    later = client.post("/api/datasets/sample", headers=H,
                        json={"n_users": 30, "days": 8, "seed": 21, "event_seed": 5, "start": "2026-02-10", "name": "modes-later"})
    assert train.status_code == 201 and later.status_code == 201
    ds, ds2 = train.json()["dataset"]["id"], later.json()["dataset"]["id"]
    versions = {}
    for mode in ("isolation_forest", "autoencoder", "hybrid"):
        r = client.post("/api/models/train", headers=H, json={"dataset_id": ds, "activate": False,
                                                               "config": {**FAST_CONFIG, "models": mode}})
        assert r.status_code == 200, r.text
        versions[mode] = r.json()["model"]["version"]
    return {"ds": ds, "ds2": ds2, "versions": versions}


# ------------------------------------------------------------------ fusion in single-model modes (unit level)

@pytest.mark.parametrize("mode", ["isolation_forest", "autoencoder"])
def test_single_mode_fusion_uses_only_its_detector(mode):
    rng = np.random.default_rng(0)
    f = HybridFusion(FusionConfig(), mode)
    present = rng.random(300)
    y = (rng.random(300) < 0.1).astype(int)
    f.fit_normalizers(present if mode == "isolation_forest" else None, present if mode == "autoencoder" else None)
    if_n, ae_n = f.normalize(present if mode == "isolation_forest" else None, present if mode == "autoencoder" else None)
    s = if_n if mode == "isolation_forest" else ae_n
    f.calibrate(if_n, ae_n, y)
    out = f.score(present if mode == "isolation_forest" else None, present if mode == "autoencoder" else None)
    np.testing.assert_allclose(out["hybrid_score"], s)  # final score = the detector's own normalised score
    assert (out["if_score"] is None) == (mode == "autoencoder") and (out["ae_score"] is None) == (mode == "isolation_forest")
    missing = "ae_threshold" if mode == "isolation_forest" else "if_threshold"
    assert getattr(f, missing) is None and f.alpha == (1.0 if mode == "isolation_forest" else 0.0)
    assert "only" in f.selection["strategy"] and f.to_dict()["mode"] == mode
    with pytest.raises(ValueError):
        f.score(present, present, alpha=0.5)


def test_fusions_pickled_before_modes_are_hybrids():
    f = HybridFusion.__new__(HybridFusion)
    f.__setstate__({"alpha": 0.3})
    assert f.mode == "hybrid" and f.uses_if and f.uses_ae


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        HybridFusion(FusionConfig(), "random_forest")


# ------------------------------------------------------------------ training and detecting per mode

@pytest.mark.parametrize("mode, present, absent", [("isolation_forest", "isolation_forest", "autoencoder"),
                                                   ("autoencoder", "autoencoder", "isolation_forest")])
def test_single_model_versions_store_no_fake_scores(client, env, mode, present, absent):
    v = env["versions"][mode]
    md = client.get(f"/api/models/{v}", headers=H).json()["metadata"]
    assert md["models"] == mode and md[absent] is None and md[present] is not None
    assert [r["key"] for r in md["comparison_test"] if r["key"] != "isolation_forest_native"] == [present]
    assert md["fusion_improvement"] is None
    run = client.post("/api/detections", headers=H, json={"dataset_id": env["ds2"], "model_version": v})
    assert run.status_code == 201, run.text
    rid = run.json()["run_id"] if "run_id" in run.json() else run.json()["id"]
    item = client.get(f"/api/detections/{rid}/results", headers=H, params={"limit": 1}).json()["items"][0]
    detail = client.get(f"/api/detections/{rid}/results/{item['record_id']}", headers=H).json()
    if absent == "autoencoder":
        assert detail["autoencoder_score"] is None and detail["autoencoder_reconstruction_error"] is None
        assert detail["ae_flag"] is None and detail["isolation_forest_score"] is not None
        assert detail["final_anomaly_score"] == pytest.approx(detail["isolation_forest_score"], abs=1e-5)
    else:
        assert detail["isolation_forest_score"] is None and detail["if_flag"] is None
        assert detail["final_anomaly_score"] == pytest.approx(detail["autoencoder_score"], abs=1e-5)
    from app.config import get_settings
    with sqlite3.connect(get_settings().db_path) as conn:
        col = "ae_score" if absent == "autoencoder" else "if_score"
        assert conn.execute(f"SELECT COUNT(*) FROM detection_results WHERE run_id = ? AND {col} IS NOT NULL", (rid,)).fetchone()[0] == 0  # noqa: S608


def test_alpha_override_on_a_single_model_is_a_clear_422(client, env):
    r = client.post("/api/detections", headers=H, json={"dataset_id": env["ds2"], "model_version": env["versions"]["isolation_forest"],
                                                          "alpha": 0.5})
    assert r.status_code == 422 and "no fusion weight" in r.json()["detail"]


def test_invalid_mode_is_rejected(client, env):
    r = client.post("/api/models/train", headers=H, json={"dataset_id": env["ds"], "config": {"models": "svm"}})
    assert r.status_code == 422


# ------------------------------------------------------------------ training log

def test_training_log_records_stages_epochs_and_metrics(client, env):
    log = client.get(f"/api/models/{env['versions']['autoencoder']}/log", headers=H)
    assert log.status_code == 200 and "attachment" in log.headers["content-disposition"]
    text = log.text
    assert "training mode: autoencoder" in text and "[stage] Training Autoencoder" in text
    assert "[stage] Training Isolation Forest" not in text
    assert "epoch   1  loss" in text and "test  Autoencoder" in text
    if_log = client.get(f"/api/models/{env['versions']['isolation_forest']}/log", headers=H).text
    assert "Isolation Forest fitted in" in if_log and "epoch" not in if_log


# ------------------------------------------------------------------ export / import

def test_chart_list_matches_the_files_of_each_mode(client, env):
    """The Reports page lists exactly the charts on disk: a single detector has no α-search chart, and every listed
    chart downloads (a fixed list in the UI used to offer alpha_search.png for single models, which was a 404)."""
    seen = {}
    for mode, v in env["versions"].items():
        r = client.get(f"/api/models/{v}/charts", headers=H)
        assert r.status_code == 200
        charts = r.json()["charts"]
        assert charts and all(c.endswith(".png") for c in charts)
        for c in charts:
            assert client.get(f"/api/models/{v}/report/{c}", headers=H).status_code == 200, (mode, c)
        seen[mode] = set(charts)
    assert "alpha_search.png" in seen["hybrid"]
    assert "alpha_search.png" not in seen["isolation_forest"] and "alpha_search.png" not in seen["autoencoder"]
    assert "ae_loss.png" in seen["autoencoder"] and "ae_loss.png" not in seen["isolation_forest"]
    assert client.get("/api/models/nope/charts", headers=H).status_code == 404
    assert client.get(f"/api/models/{env['versions']['hybrid']}/charts").status_code == 401


def _export(client, version) -> bytes:
    r = client.get(f"/api/models/{version}/export", headers=H)
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    return r.content


def _import(client, data: bytes):
    return client.post("/api/models/import", headers=H, files={"file": ("m.zip", io.BytesIO(data), "application/zip")})


def _rezip(data: bytes, change) -> bytes:
    """Copy a bundle, letting ``change(name, bytes)`` return new bytes (or None to drop the file)."""
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as src, zipfile.ZipFile(out, "w") as dst:
        for name in src.namelist():
            new = change(name, src.read(name))
            if new is not None:
                dst.writestr(name, new)
    return out.getvalue()


def test_export_contains_model_report_log_readme_and_checksums(client, env):
    data = _export(client, env["versions"]["hybrid"])
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        manifest = json.loads(z.read("manifest.json"))
        readme = z.read("README.txt").decode()
    assert {"model/training.log", "model/autoencoder.keras", "model/isolation_forest.joblib", "report/report.md"} <= names
    assert set(manifest["files"]) == names - {"manifest.json", "README.txt"}
    assert manifest["model"]["models"] == "hybrid" and "Hybrid" in readme and "trust" in readme


def test_import_round_trip_into_a_fresh_registry_slot(client, env):
    v = env["versions"]["isolation_forest"]
    data = _export(client, v)
    assert _import(client, data).status_code == 409  # already installed here
    client.post(f"/api/models/{env['versions']['hybrid']}/activate", headers=H)
    assert client.delete(f"/api/models/{v}", headers=H).status_code == 204
    r = _import(client, data)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"]["version"] == v and not body["model"]["is_active"] and body["warnings"] == []  # same install, same key
    assert body["model"]["summary"]["imported"]["same_pseudonym_key"] is True
    assert client.post(f"/api/models/{v}/activate", headers=H).status_code == 200
    run = client.post("/api/detections", headers=H, json={"dataset_id": env["ds2"]})
    assert run.status_code == 201 and run.json()["model_version"] == v
    assert client.get(f"/api/models/{v}/log", headers=H).status_code == 200
    client.post(f"/api/models/{env['versions']['hybrid']}/activate", headers=H)


@pytest.mark.parametrize("attack, message", [
    (lambda n, b: b + b"x" if n == "model/fusion.joblib" else b, "checksum mismatch"),
    (lambda n, b: None if n == "model/fusion.joblib" else b, "do not match its manifest"),
    (lambda n, b: json.dumps({**json.loads(b), "version": "../../etc"}).encode() if n == "manifest.json" else b, "invalid model version"),
    (lambda n, b: json.dumps({**json.loads(b), "feature_schema_version": 999}).encode() if n == "manifest.json" else b, "feature schema"),
    (lambda n, b: json.dumps({**json.loads(b), "format": "other"}).encode() if n == "manifest.json" else b, "unknown format"),
])
def test_tampered_or_foreign_bundles_are_refused(client, env, attack, message):
    data = _rezip(_export(client, env["versions"]["autoencoder"]), attack)
    r = _import(client, data)
    assert r.status_code in (409, 422) and message in r.json()["detail"], r.text


def test_path_traversal_and_extra_files_are_refused(client, env):
    data = _export(client, env["versions"]["autoencoder"])
    for evil in ("../evil.py", "model/../../evil.py", "/abs/evil.py", "model/evil.py"):
        out = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(data)) as src, zipfile.ZipFile(out, "w") as dst:
            for name in src.namelist():
                dst.writestr(name, src.read(name))
            dst.writestr(evil, b"print('pwned')")
        r = _import(client, out.getvalue())
        assert r.status_code == 422 and "unexpected file" in r.json()["detail"], evil


def test_not_a_zip_is_refused(client):
    r = _import(client, b"definitely not a zip")
    assert r.status_code == 422 and "not a zip" in r.json()["detail"]


def test_different_pseudonym_key_gives_a_warning(client, env, monkeypatch):
    from app.services import bundles
    v = env["versions"]["autoencoder"]
    data = _export(client, v)
    client.post(f"/api/models/{env['versions']['hybrid']}/activate", headers=H)
    assert client.delete(f"/api/models/{v}", headers=H).status_code == 204
    monkeypatch.setattr(bundles, "key_fingerprint", lambda: "0" * 16)  # as if this were another installation
    body = _import(client, data).json()
    assert body["model"]["version"] == v and any("different pseudonym key" in w for w in body["warnings"])


# ------------------------------------------------------------------ database migration

def test_old_not_null_detector_columns_are_relaxed_without_losing_rows(tmp_path, monkeypatch):
    from app.config import reset_settings
    from app.core import db
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE detection_results (run_id INTEGER NOT NULL, record_id INTEGER NOT NULL, split TEXT,
            history_status TEXT NOT NULL, if_raw REAL NOT NULL, if_score REAL NOT NULL, if_pred INTEGER NOT NULL,
            ae_error REAL NOT NULL, ae_score REAL NOT NULL, ae_pred INTEGER NOT NULL, hybrid_score REAL NOT NULL,
            is_suspicious INTEGER NOT NULL, is_review INTEGER NOT NULL DEFAULT 0, hour_surprise REAL, reasons TEXT,
            PRIMARY KEY (run_id, record_id));
        INSERT INTO detection_results VALUES (1, 7, 'test', 'established', 0.1, 0.2, 0, 0.3, 0.4, 1, 0.5, 1, 0, 2.5, '[]');
    """)
    conn.commit()
    conn.close()
    monkeypatch.setenv("LAD_DB_PATH", str(path))
    reset_settings()
    try:
        db.init_db()
        db.init_db()  # idempotent
        with db.session() as c:
            notnull = {r[1]: r[3] for r in c.execute("PRAGMA table_info(detection_results)")}
            row = c.execute("SELECT if_raw, ae_pred, hybrid_score, hour_surprise FROM detection_results").fetchone()
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'index')")}
        assert notnull["if_raw"] == 0 and notnull["ae_pred"] == 0 and notnull["hybrid_score"] == 1
        assert tuple(row) == (0.1, 1, 0.5, 2.5)
        assert "detection_results_old" not in tables and "ix_results_run_susp" in tables
    finally:
        monkeypatch.delenv("LAD_DB_PATH")
        reset_settings()
