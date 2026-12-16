"""API hardening: summary, jobs persistence, auth throttling, security headers, search, result detail."""
import time

import pytest
from fastapi.testclient import TestClient

from tests.conftest import API_KEY, FAST_CONFIG

H = {"X-API-Key": API_KEY}


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def run(client, small_dataset):
    csv = small_dataset.to_csv(index=False).encode()
    ds = client.post("/api/datasets", headers=H, files={"file": ("h.csv", csv, "text/csv")}).json()["dataset"]
    out = client.post("/api/models/train", headers=H, json={"dataset_id": ds["id"], "config": FAST_CONFIG}).json()
    return {"dataset": ds, "run_id": out["training_run_id"], "version": out["model"]["version"]}


def test_summary_reports_counts_and_active_model(client, run):
    s = client.get("/api/summary", headers=H).json()
    assert s["counts"]["datasets"] >= 1 and s["counts"]["models"] >= 1
    assert s["active_model"]["version"] and 0 <= s["active_model"]["threshold"] <= 1
    assert s["latest_run_id"] is not None and isinstance(s["jobs_running"], list)


def test_dataset_list_includes_user_counts(client, run, small_dataset):
    listed = {d["id"]: d for d in client.get("/api/datasets", headers=H).json()}
    assert listed[run["dataset"]["id"]]["n_users"] == small_dataset["user_id"].nunique()


def test_security_headers_and_request_id(client):
    r = client.get("/api/summary", headers={**H, "X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert "default-src 'none'" in r.headers["Content-Security-Policy"]
    assert "no-store" in r.headers["Cache-Control"]
    generated = client.get("/health").headers["X-Request-ID"]
    assert len(generated) >= 8


def test_errors_are_json_with_request_id(client):
    r = client.get("/api/detections/999999", headers=H)
    assert r.status_code == 404
    body = r.json()
    assert "detail" in body and body["request_id"] == r.headers["X-Request-ID"]
    r = client.get("/api/detections/1/results", headers=H, params={"min_score": 5})
    assert r.status_code == 422 and "request_id" in r.json()


def test_auth_failures_are_throttled(client):
    from app.api.deps import MAX_FAILURES, reset_throttle
    reset_throttle()
    try:
        for _ in range(MAX_FAILURES):
            assert client.get("/api/summary", headers={"X-API-Key": "nope"}).status_code == 401
        r = client.get("/api/summary", headers={"X-API-Key": "nope"})
        assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0
        # while throttled even the right key is refused, so guessing cannot continue
        assert client.get("/api/summary", headers=H).status_code == 429
    finally:
        reset_throttle()
    assert client.get("/api/summary", headers=H).status_code == 200


def test_results_search_and_detail(client, run):
    rid = run["run_id"]
    first = client.get(f"/api/detections/{rid}/results", headers=H, params={"limit": 1, "sort": "score_desc"}).json()["items"][0]
    prefix = first["ip_address"].rsplit(".", 1)[0]
    hits = client.get(f"/api/detections/{rid}/results", headers=H, params={"search": prefix, "limit": 200}).json()
    assert hits["total"] >= 1
    assert all(prefix in (i["ip_address"] or "") or prefix in i["user_token"] for i in hits["items"])
    # LIKE wildcards are escaped: a bare "%" must not match everything
    assert client.get(f"/api/detections/{rid}/results", headers=H, params={"search": "%"}).json()["total"] == 0
    d = client.get(f"/api/detections/{rid}/results/{first['record_id']}", headers=H).json()
    assert d["record_id"] == first["record_id"] and d["run"]["id"] == rid
    assert d["user_logins_before_in_run"] >= 0
    assert client.get(f"/api/detections/{rid}/results/0", headers=H).status_code == 404


def test_background_job_progress_is_persisted(client, run):
    r = client.post("/api/detections", headers=H, json={"dataset_id": run["dataset"]["id"], "background": True})
    job_id = r.json()["job"]["id"]
    for _ in range(240):
        job = client.get(f"/api/jobs/{job_id}", headers=H).json()
        if job["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.25)
    assert job["status"] == "succeeded", job
    assert job["result"]["run_id"] > 0
    stages = [p["stage"] for p in job["progress"]]
    assert stages and all(p["status"] == "done" for p in job["progress"])
    listed = client.get("/api/jobs", headers=H, params={"kind": "detection"}).json()
    assert any(j["id"] == job_id for j in listed)


def test_interrupted_jobs_are_marked_failed():
    from app.core import db
    from app.services import jobs
    with db.session() as conn:
        conn.execute("INSERT INTO jobs (id, kind, status, created_at, params, progress) VALUES ('stuck1', 'training', 'running', ?, '{}', '[]')",
                     (db.utcnow_iso(),))
    assert jobs.mark_interrupted() >= 1
    j = jobs.get("stuck1")
    assert j["status"] == "failed" and "restart" in j["error"]


def test_second_background_training_is_rejected(client, run):
    first = client.post("/api/models/train", headers=H, json={"dataset_id": run["dataset"]["id"], "config": FAST_CONFIG,
                                                              "background": True, "activate": False})
    assert first.status_code == 200
    second = client.post("/api/models/train", headers=H, json={"dataset_id": run["dataset"]["id"], "config": FAST_CONFIG,
                                                               "background": True, "activate": False})
    assert second.status_code == 409
    job_id = first.json()["job"]["id"]
    for _ in range(240):
        if client.get(f"/api/jobs/{job_id}", headers=H).json()["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.5)
