"""End-to-end acceptance tests (AC-01 .. AC-12) through the REST API."""
import io
import sqlite3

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
def trained(client, small_dataset):
    csv = small_dataset.to_csv(index=False).encode()
    r = client.post("/api/datasets", headers=H, files={"file": ("logins.csv", io.BytesIO(csv), "text/csv")})
    assert r.status_code == 201, r.text
    ds = r.json()["dataset"]
    r = client.post("/api/models/train", headers=H, json={"dataset_id": ds["id"], "config": FAST_CONFIG})
    assert r.status_code == 200, r.text
    return {"dataset": ds, "train": r.json()}


def test_health_and_auth(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/api/datasets").status_code == 401
    assert client.get("/api/datasets", headers={"X-API-Key": "wrong"}).status_code == 401


def test_ac01_ac03_valid_upload(trained):
    ds = trained["dataset"]
    assert ds["status"] == "valid" and ds["n_rows"] > 500 and ds["has_labels"]
    assert "location" in ds["available_attributes"]


def test_ac02_invalid_uploads(client):
    r = client.post("/api/datasets", headers=H, files={"file": ("x.csv", b"name,when\na,b\n", "text/csv")})
    assert r.status_code == 422 and "Missing required column" in r.json()["errors"][0]
    r = client.post("/api/datasets", headers=H, files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 422 and ".csv" in r.json()["errors"][0]


def test_raw_identifiers_never_stored(client, trained, small_dataset):
    from app.config import get_settings
    conn = sqlite3.connect(get_settings().db_path)
    users = {r[0] for r in conn.execute("SELECT DISTINCT user_token FROM login_records")}
    ips = {r[0] for r in conn.execute("SELECT DISTINCT ip_masked FROM login_records")}
    conn.close()
    assert not users & set(small_dataset["user_id"])
    assert all(u.startswith("u_") for u in users)
    assert not ips & set(small_dataset["ip_address"])
    tok = client.post("/api/users/lookup", headers=H, json={"user_id": "emp0001"}).json()["user_token"]
    assert tok in users


def test_ac04_to_ac09_training_outputs(client, trained):
    model = trained["train"]["model"]
    s = model["summary"]
    assert 0 <= s["alpha"] <= 1 and 0 <= s["threshold"] <= 1
    md = client.get(f"/api/models/{model['version']}", headers=H).json()["metadata"]
    assert "country_new" in md["features"]["numeric"]                # AC-04
    assert md["autoencoder"]["architecture"].startswith(str(len(md["features"]["model_inputs"])))
    assert md["split"]["strategy"] == "chronological"
    res = client.get(f"/api/detections/{trained['train']['training_run_id']}/results", headers=H, params={"limit": 5}).json()
    item = res["items"][0]
    for key in ("isolation_forest_score", "autoencoder_reconstruction_error", "final_anomaly_score", "classification"):
        assert key in item                                             # AC-05..AC-09
    assert item["classification"] in ("normal", "suspicious", "review")


def test_ac10_dashboard(client, trained):
    d = client.get(f"/api/detections/{trained['train']['training_run_id']}/dashboard", headers=H).json()
    ov = d["overview"]
    assert ov["total_records"] == ov["normal"] + ov["suspicious"] + ov["review"]
    assert len(d["activity"]["by_hour"]) == 24 and len(d["activity"]["by_weekday"]) == 7
    assert d["scores"]["hybrid_score"]["normal"]
    assert "not a confirmed security incident" in ov["disclaimer"]


def test_ac11_ac12_evaluation(client, trained):
    v = trained["train"]["model"]["version"]
    ev = client.get(f"/api/models/{v}/evaluation", headers=H).json()
    models = {r["key"]: r for r in ev["comparison_test"]}
    assert {"isolation_forest", "autoencoder", "hybrid"} <= set(models)
    for r in models.values():
        for m in ("precision", "recall", "f1", "false_positive_rate"):
            assert 0 <= r[m] <= 1
    assert "hybrid_beats_both_on_f1" in ev["fusion_improvement"]
    report = client.get(f"/api/models/{v}/report", headers=H)
    assert report.status_code == 200 and "Evaluation on the test split" in report.text
    assert client.get(f"/api/models/{v}/report/comparison.png", headers=H).status_code == 200
    assert client.get(f"/api/models/{v}/report/..%2F..%2Fconfig.json", headers=H).status_code == 404


def test_detection_on_new_data_and_filters(client, trained):
    from app.data.synthetic import generate_login_dataset
    future = generate_login_dataset(n_users=40, days=10, anomaly_rate=0.05, seed=3, event_seed=11, start="2026-03-01")
    r = client.post("/api/datasets", headers=H, files={"file": ("future.csv", future.to_csv(index=False).encode(), "text/csv")})
    ds2 = r.json()["dataset"]
    run = client.post("/api/detections", headers=H, json={"dataset_id": ds2["id"]}).json()
    assert run["kind"] == "detection" and run["n_records"] == ds2["n_rows"]
    assert run["metrics"]["all"]["hybrid"]["f1"] >= 0
    susp = client.get(f"/api/detections/{run['id']}/results", headers=H, params={"classification": "suspicious"}).json()
    assert all(i["classification"] == "suspicious" for i in susp["items"])
    if susp["items"]:
        assert susp["items"][0]["reasons"] or susp["items"][0]["ae_top_features"]
    strict = client.post("/api/detections", headers=H, json={"dataset_id": ds2["id"], "threshold": (1 + run["threshold"]) / 2}).json()
    assert strict["n_suspicious"] <= run["n_suspicious"]
    csv = client.get(f"/api/detections/{run['id']}/export.csv", headers=H)
    assert csv.status_code == 200 and csv.text.startswith("record_id")


def test_user_baselines(client, trained):
    v = trained["train"]["model"]["version"]
    users = client.get(f"/api/models/{v}/users", headers=H).json()
    tok = users["items"][0]["user_token"]
    prof = client.get(f"/api/models/{v}/users/{tok}", headers=H).json()
    assert prof["total_logins"] > 0 and len(prof["hour_distribution"]) == 24


def test_background_training_job(client, trained):
    import time
    r = client.post("/api/models/train", headers=H, json={"dataset_id": trained["dataset"]["id"], "config": FAST_CONFIG,
                                                          "background": True, "activate": False}).json()
    job_id = r["job"]["id"]
    for _ in range(240):
        job = client.get(f"/api/jobs/{job_id}", headers=H).json()
        if job["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.5)
    assert job["status"] == "succeeded", job
    models = client.get("/api/models", headers=H).json()
    assert len(models) >= 2 and sum(m["is_active"] for m in models) == 1
