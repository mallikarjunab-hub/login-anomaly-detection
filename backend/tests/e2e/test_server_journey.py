"""E2E: an administrator's journey against a real server process, over HTTP, in the order the dashboard uses it."""
import io

import pandas as pd
import pytest

from app import __version__
from tests.conftest import FAST_CONFIG
from tests.e2e.conftest import BACKEND, E2E_KEY, Server

DASHBOARD_BUILT = (BACKEND.parent / "frontend" / "out" / "index.html").exists()


@pytest.fixture(scope="module")
def journey(server):
    """Upload -> background training -> background detection, exactly as the dashboard does it."""
    csv = server.api("GET", "/api/datasets/sample.csv?n_users=30&days=30&seed=21")
    assert csv.status_code == 200
    up = server.api("POST", "/api/datasets", files={"file": ("logins.csv", csv.content, "text/csv")}, data={"name": "e2e"})
    assert up.status_code == 201, up.text
    ds = up.json()["dataset"]

    tr = server.api("POST", "/api/models/train", json={"dataset_id": ds["id"], "config": FAST_CONFIG, "background": True})
    assert tr.status_code == 200, tr.text
    train_job = server.wait_job(tr.json()["job"]["id"])
    assert train_job["status"] == "succeeded", train_job.get("error")

    later = server.api("POST", "/api/datasets/sample", json={"n_users": 30, "days": 8, "seed": 21, "event_seed": 5,
                                                              "start": "2026-02-10", "name": "e2e-later"})
    assert later.status_code == 201, later.text
    det = server.api("POST", "/api/detections", json={"dataset_id": later.json()["dataset"]["id"], "background": True})
    det_job = server.wait_job(det.json()["job"]["id"])
    assert det_job["status"] == "succeeded", det_job.get("error")
    return {"dataset": ds, "train_job": train_job, "version": train_job["result"]["model_version"],
            "run_id": det_job["result"]["run_id"]}


def test_health_and_security_headers(server):
    r = server.api("GET", "/health")
    assert r.json()["status"] == "ok" and r.json()["version"] == __version__
    for h in ("X-Content-Type-Options", "X-Frame-Options", "Referrer-Policy", "X-Request-ID"):
        assert h in r.headers, h


def test_sign_in_gate(server):
    assert server.api("GET", "/api/summary", headers={"X-API-Key": "wrong"}).status_code == 401
    assert server.api("GET", "/api/summary").status_code == 200


def test_jwt_sign_in_over_http(server):
    """The dashboard's flow on a real server: key -> token once, then Bearer only."""
    r = server.api("POST", "/api/auth/token", headers={"X-API-Key": ""}, json={"api_key": E2E_KEY})
    assert r.status_code == 200
    token = r.json()["access_token"]
    bearer = {"X-API-Key": "", "Authorization": f"Bearer {token}"}
    assert server.api("GET", "/api/summary", headers=bearer).status_code == 200
    assert server.api("GET", "/api/summary", headers={**bearer, "Authorization": f"Bearer {token}x"}).status_code == 401
    assert server.api("POST", "/api/auth/token", headers={"X-API-Key": ""}, json={"api_key": "wrong"}).status_code == 401


@pytest.mark.skipif(not DASHBOARD_BUILT, reason="dashboard not built (make build)")
def test_dashboard_pages_are_served(server):
    for path in ("/", "/detections/", "/models/", "/reports/", "/users/", "/datasets/"):
        r = server.api("GET", path, headers={"X-API-Key": ""})
        assert r.status_code == 200 and "<html" in r.text.lower(), path
        assert "Content-Security-Policy" in r.headers


def test_training_job_reports_every_stage(journey):
    stages = [s["stage"] for s in journey["train_job"]["progress"]]
    for expected in ("Training Isolation Forest", "Training Autoencoder", "Calibrating hybrid fusion on validation",
                     "Calibrating the Review level"):
        assert expected in stages
    assert all(s["status"] == "done" for s in journey["train_job"]["progress"])


def test_overview_dashboard(server, journey):
    s = server.api("GET", "/api/summary").json()
    assert s["active_model"]["version"] == journey["version"] and s["latest_run_id"] == journey["run_id"]
    d = server.api("GET", f"/api/detections/{journey['run_id']}/dashboard").json()
    o = d["overview"]
    assert o["normal"] + o["suspicious"] + o["review"] == o["total_records"] > 0
    assert {"normal", "suspicious", "review"} == {c["value"] for c in d["distribution"]["classification"]}


def test_detections_triage(server, journey):
    rid = journey["run_id"]
    sus = server.api("GET", f"/api/detections/{rid}/results?classification=suspicious&limit=5").json()
    rev = server.api("GET", f"/api/detections/{rid}/results?classification=review&limit=5").json()
    for page, cls in ((sus, "suspicious"), (rev, "review")):
        for item in page["items"]:
            assert item["classification"] == cls
            detail = server.api("GET", f"/api/detections/{rid}/results/{item['record_id']}").json()
            assert detail["reasons"], "every flagged login needs an explanation"
    if rev["items"]:
        assert "Review level" in server.api("GET", f"/api/detections/{rid}/results/{rev['items'][0]['record_id']}").json()["reasons"][0]


def test_reports_and_exports(server, journey):
    v, rid = journey["version"], journey["run_id"]
    assert "## 6. Review level" in server.api("GET", f"/api/models/{v}/report").text
    ev = server.api("GET", f"/api/models/{v}/evaluation").json()
    assert {r["model"] for r in ev["comparison_test"]} >= {"Isolation Forest", "Autoencoder"}
    csv = server.api("GET", f"/api/detections/{rid}/export.csv")
    assert csv.headers["content-disposition"].startswith("attachment")
    assert len(pd.read_csv(io.StringIO(csv.text))) == server.api("GET", f"/api/detections/{rid}").json()["n_suspicious"]


def test_download_link_with_key_in_query_still_works(server, journey):
    # the dashboard's export buttons use fetch + header; the query fallback exists for plain download links
    r = server.api("GET", f"/api/detections/{journey['run_id']}/export.csv?api_key=e2e-admin-key", headers={"X-API-Key": ""})
    assert r.status_code == 200


def test_state_survives_a_restart(server, journey, tmp_path_factory):
    """Stop the server and start a new process on the same data: models, runs and jobs are still there."""
    server.stop()
    again = Server(server.base).start()
    try:
        assert again.api("GET", "/api/summary").json()["active_model"]["version"] == journey["version"]
        assert again.api("GET", f"/api/jobs/{journey['train_job']['id']}").json()["status"] == "succeeded"
        assert again.api("GET", f"/api/detections/{journey['run_id']}/results?limit=1").json()["total"] > 0
    finally:
        again.stop()
