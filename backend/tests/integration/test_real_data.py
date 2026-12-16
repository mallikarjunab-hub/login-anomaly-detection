"""Integration on real-format data: a slice of the public RBA login data set (tests/fixtures/README.md)."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import API_KEY, FAST_CONFIG

H = {"X-API-Key": API_KEY}
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "rba_sample.csv"
PRESET = Path(__file__).resolve().parents[3] / "configs" / "rba.json"


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def uploaded(client):
    r = client.post("/api/datasets", headers=H, files={"file": ("rba_sample.csv", FIXTURE.read_bytes(), "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["dataset"]


def test_real_header_maps_to_the_right_attributes(client):
    rep = client.post("/api/datasets/validate", headers=H, files={"file": ("rba.csv", FIXTURE.read_bytes(), "text/csv")}).json()
    m = rep["column_mapping"]
    assert m["browser"] == "Browser Name and Version" and m["device"] == "Device Type"
    assert m["label"] == "Is Account Takeover" and m["login_status"] == "Login Successful"
    assert m["location"] == "Country+Region+City"
    assert "session_duration" not in m  # RTT is latency, not a session length
    assert rep["rows_valid"] == rep["rows_raw"] == 1208 and not rep["invalid_rows"]
    assert "Is Attack IP" in rep["unused_columns"]


def test_upload_keeps_every_row_and_label(uploaded):
    assert uploaded["n_rows"] == 1208 and uploaded["has_labels"]
    assert {"ip_address", "location", "device", "browser", "login_status", "label"} <= set(uploaded["available_attributes"])


def test_train_with_the_rba_preset_and_explain(client, uploaded):
    import json
    cfg = json.loads(PRESET.read_text())
    cfg.update({k: v for k, v in FAST_CONFIG.items() if k != "features"})
    out = client.post("/api/models/train", headers=H, json={"dataset_id": uploaded["id"], "config": cfg, "activate": False})
    assert out.status_code == 200, out.text
    version = out.json()["model"]["version"]
    md = client.get(f"/api/models/{version}", headers=H).json()["metadata"]
    names = md["features"]["numeric"]
    assert "country_global_rarity" in names and "hour_sin" not in names and "is_failed" not in names
    assert md["features"]["categorical"] == []
    run_id = out.json()["training_run_id"]
    top = client.get(f"/api/detections/{run_id}/results?limit=5", headers=H).json()["items"]
    assert top and all(item["reasons"] for item in top)
