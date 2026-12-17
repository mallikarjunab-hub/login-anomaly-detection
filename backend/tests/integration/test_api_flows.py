"""Integration: FastAPI routes + SQLite + model artifacts + background jobs working together."""
import io
import time

import pandas as pd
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
def env(client):
    """A trained model on one synthetic period and a second, later period of the same users."""
    train = client.post("/api/datasets/sample", headers=H, json={"n_users": 30, "days": 30, "seed": 11, "name": "it-train"})
    assert train.status_code == 201, train.text
    later = client.post("/api/datasets/sample", headers=H,
                        json={"n_users": 30, "days": 10, "seed": 11, "event_seed": 99, "start": "2026-02-10", "name": "it-later"})
    assert later.status_code == 201, later.text
    ds, ds2 = train.json()["dataset"], later.json()["dataset"]
    out = client.post("/api/models/train", headers=H, json={"dataset_id": ds["id"], "config": FAST_CONFIG})
    assert out.status_code == 200, out.text
    run = client.post("/api/detections", headers=H, json={"dataset_id": ds2["id"]})
    assert run.status_code == 201, run.text
    return {"ds": ds, "ds2": ds2, "version": out.json()["model"]["version"], "run": run.json()}


def wait_job(client, job_id, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        j = client.get(f"/api/jobs/{job_id}", headers=H).json()
        if j["status"] in ("succeeded", "failed"):
            return j
        time.sleep(0.3)
    raise AssertionError(f"job {job_id} did not finish")


# ------------------------------------------------------------------ authentication on every route

def test_every_api_route_requires_the_key(client):
    from app.api.deps import reset_throttle
    from app.main import app
    open_routes = {"/api/health", "/health", "/api/auth/token", "/api/auth/login"}  # the two sign-in routes
    checked = 0
    try:
        _probe_routes(client, app, open_routes, reset_throttle, checked)
    finally:
        reset_throttle()  # the probes are failed attempts: do not leave this client locked out


def _api_routes(app):
    """Every (path, methods) the app serves: the public OpenAPI schema plus a walk of the route tree, so routes hidden
    from the schema are covered too. FastAPI >= 0.13x nests included routers (original_router) instead of flattening."""
    found = {}
    for path, ops in app.openapi()["paths"].items():
        found.setdefault(path, set()).update(m.upper() for m in ops)

    def walk(routes, prefix=""):
        for r in routes:
            inner = getattr(getattr(r, "original_router", None), "routes", None)
            if inner is not None:
                walk(inner, prefix)
            elif getattr(r, "methods", None):
                found.setdefault(prefix + r.path, set()).update(r.methods)
    walk(app.routes)
    return found


def _probe_routes(client, app, open_routes, reset_throttle, checked):
    for path, methods in _api_routes(app).items():
        if not path.startswith("/api") or path in open_routes:
            continue
        url = path.replace("{dataset_id}", "1").replace("{run_id}", "1").replace("{record_id}", "1") \
                  .replace("{version}", "v").replace("{user_token}", "u").replace("{job_id}", "j").replace("{filename}", "f.png") \
                  .replace("{account_id}", "1")
        for method in methods - {"HEAD", "OPTIONS"}:
            reset_throttle()
            r = client.request(method, url, headers={"X-API-Key": "wrong-key-" + method})
            assert r.status_code == 401, f"{method} {url} -> {r.status_code}"
            checked += 1
    assert checked >= 25


# ------------------------------------------------------------------ datasets

def test_dataset_records_paging_is_consistent(client, env):
    ds = env["ds"]
    a = client.get(f"/api/datasets/{ds['id']}/records?limit=20&offset=0", headers=H).json()
    b = client.get(f"/api/datasets/{ds['id']}/records?limit=20&offset=20", headers=H).json()
    ids_a, ids_b = [r["id"] for r in a["items"]], [r["id"] for r in b["items"]]
    assert len(ids_a) == 20 and not set(ids_a) & set(ids_b)
    assert a["total"] == ds["n_rows"]


def test_validate_only_does_not_store(client, env):
    before = len(client.get("/api/datasets", headers=H).json())
    csv = client.get("/api/datasets/sample.csv?n_users=10&days=10", headers=H)
    assert csv.status_code == 200 and csv.headers["content-type"].startswith("text/csv")
    rep = client.post("/api/datasets/validate", headers=H, files={"file": ("s.csv", csv.content, "text/csv")})
    assert rep.status_code == 200 and rep.json()["rows_valid"] > 0
    assert len(client.get("/api/datasets", headers=H).json()) == before


def test_upload_with_all_invalid_rows_is_rejected_with_reasons(client):
    df = pd.DataFrame({"user_id": ["a"] * 30, "timestamp": ["not a date"] * 30})
    r = client.post("/api/datasets", headers=H, files={"file": ("bad.csv", df.to_csv(index=False).encode(), "text/csv")})
    assert r.status_code == 422
    body = r.json()
    assert body["detail"] and "request_id" in body


@pytest.mark.parametrize("payload", [{"days": 3}, {"n_users": 1}, {"anomaly_rate": 0.5}, {"start": "05/01/2026"}])
def test_sample_request_validation(client, payload):
    assert client.post("/api/datasets/sample", headers=H, json=payload).status_code == 422


# ------------------------------------------------------------------ models

def test_unknown_resources_are_404(client, env):
    for url in ("/api/datasets/999999", "/api/datasets/999999/records", "/api/models/nope", "/api/models/nope/evaluation",
                "/api/detections/999999", "/api/detections/999999/dashboard", "/api/detections/999999/results",
                f"/api/detections/{env['run']['id']}/results/999999999", "/api/jobs/nope",
                f"/api/models/{env['version']}/users/u_doesnotexist"):
        assert client.get(url, headers=H).status_code == 404, url
    assert client.post("/api/models/train", headers=H, json={"dataset_id": 999999}).status_code == 404
    assert client.post("/api/detections", headers=H, json={"dataset_id": 999999}).status_code == 404
    assert client.post("/api/detections", headers=H, json={"dataset_id": env["ds2"]["id"], "model_version": "nope"}).status_code == 404


def test_invalid_training_config_is_422(client, env):
    r = client.post("/api/models/train", headers=H, json={"dataset_id": env["ds"]["id"], "config": {"split": {"train": 0.9, "validation": 0.2}}})
    assert r.status_code == 422


def test_report_and_assets(client, env):
    v = env["version"]
    md = client.get(f"/api/models/{v}/report", headers=H)
    assert md.status_code == 200 and "Review level" in md.text
    pngs = [line.split("(")[1].rstrip(")") for line in md.text.splitlines() if line.startswith("![")]
    assert pngs, "report should embed charts"
    img = client.get(f"/api/models/{v}/report/{pngs[0]}", headers=H)
    assert img.status_code == 200 and img.content[:4] == b"\x89PNG"


@pytest.mark.parametrize("name", ["../../secrets/admin_api_key.txt", "..%2F..%2Fmetadata.json", "report.py", "missing.png"])
def test_report_assets_cannot_escape_the_report_folder(client, env, name):
    assert client.get(f"/api/models/{env['version']}/report/{name}", headers=H).status_code == 404


def test_user_lookup_matches_model_baselines(client, env):
    v = env["version"]
    users = client.get(f"/api/models/{v}/users?limit=5", headers=H).json()
    assert users["total"] >= 25 and len(users["items"]) == 5
    token = client.post("/api/users/lookup", headers=H, json={"user_id": "emp0001"}).json()["user_token"]
    prof = client.get(f"/api/models/{v}/users/{token}", headers=H)
    assert prof.status_code == 200 and prof.json()["user_token"] == token
    only = client.get(f"/api/models/{v}/users?q={token[2:8]}", headers=H).json()
    assert any(u["user_token"] == token for u in only["items"])


def test_activate_and_delete_model(client, env):
    second = client.post("/api/models/train", headers=H,
                         json={"dataset_id": env["ds"]["id"], "config": FAST_CONFIG, "activate": False}).json()["model"]["version"]
    models = {m["version"]: m for m in client.get("/api/models", headers=H).json()}
    assert models[env["version"]]["is_active"] and not models[second]["is_active"]
    assert client.post(f"/api/models/{second}/activate", headers=H).status_code == 200
    assert client.get("/api/summary", headers=H).json()["active_model"]["version"] == second
    # the active model cannot be deleted; switch back first
    assert client.delete(f"/api/models/{second}", headers=H).status_code == 409
    client.post(f"/api/models/{env['version']}/activate", headers=H)
    assert client.delete(f"/api/models/{second}", headers=H).status_code == 204
    assert client.get(f"/api/models/{second}", headers=H).status_code == 404


# ------------------------------------------------------------------ detection

def test_threshold_and_alpha_overrides(client, env):
    strict = client.post("/api/detections", headers=H, json={"dataset_id": env["ds2"]["id"], "threshold": 1.0}).json()
    loose = client.post("/api/detections", headers=H, json={"dataset_id": env["ds2"]["id"], "threshold": 0.0}).json()
    assert strict["n_suspicious"] <= env["run"]["n_suspicious"] <= loose["n_suspicious"] == loose["n_records"]
    assert loose["n_review"] == 0  # everything is already an alert
    a1 = client.post("/api/detections", headers=H, json={"dataset_id": env["ds2"]["id"], "alpha": 1.0}).json()
    assert a1["alpha"] == 1.0
    for r in (strict, loose, a1):
        assert client.delete(f"/api/detections/{r['id']}", headers=H).status_code == 204


def test_without_history_more_users_are_new(client, env):
    cold = client.post("/api/detections", headers=H, json={"dataset_id": env["ds2"]["id"], "use_history": False}).json()
    d_hot = client.get(f"/api/detections/{env['run']['id']}/dashboard", headers=H).json()["overview"]
    d_cold = client.get(f"/api/detections/{cold['id']}/dashboard", headers=H).json()["overview"]
    assert d_cold["insufficient_history_records"] > d_hot["insufficient_history_records"]
    client.delete(f"/api/detections/{cold['id']}", headers=H)


def test_results_paging_filters_and_sorting(client, env):
    rid = env["run"]["id"]
    base = f"/api/detections/{rid}/results"
    p1 = client.get(f"{base}?limit=25&offset=0", headers=H).json()
    p2 = client.get(f"{base}?limit=25&offset=25", headers=H).json()
    assert p1["total"] == env["run"]["n_records"]
    assert not {r["record_id"] for r in p1["items"]} & {r["record_id"] for r in p2["items"]}
    scores = [r["final_anomaly_score"] for r in p1["items"] + p2["items"]]
    assert scores == sorted(scores, reverse=True)
    asc = client.get(f"{base}?sort=time_asc&limit=50", headers=H).json()["items"]
    assert [r["timestamp"] for r in asc] == sorted(r["timestamp"] for r in asc)
    hi = client.get(f"{base}?min_score=0.6&limit=1000", headers=H).json()
    assert all(r["final_anomaly_score"] >= 0.6 for r in hi["items"])
    counts = {c: client.get(f"{base}?classification={c}&limit=1", headers=H).json()["total"] for c in ("suspicious", "review", "normal")}
    assert sum(counts.values()) == p1["total"]
    assert counts["suspicious"] == env["run"]["n_suspicious"] and counts["review"] == env["run"]["n_review"]
    assert client.get(f"{base}?classification=maybe", headers=H).status_code == 422
    assert client.get(f"{base}?min_score=2", headers=H).status_code == 422


def test_export_variants(client, env):
    rid = env["run"]["id"]
    sus = pd.read_csv(io.StringIO(client.get(f"/api/detections/{rid}/export.csv", headers=H).text))
    allr = pd.read_csv(io.StringIO(client.get(f"/api/detections/{rid}/export.csv?only_suspicious=false", headers=H).text))
    rev = pd.read_csv(io.StringIO(client.get(f"/api/detections/{rid}/export.csv?classification=review", headers=H).text))
    assert len(sus) == env["run"]["n_suspicious"] and len(allr) == env["run"]["n_records"] and len(rev) == env["run"]["n_review"]
    assert set(sus["classification"]) <= {"suspicious"} and set(rev["classification"]) <= {"review"}
    # only pseudonymous / masked identifiers leave the system
    assert "user_id" not in allr.columns and allr["user_token"].str.startswith("u_").all()
    assert allr["ip_address"].dropna().str.endswith((".x", "/48")).all()


def test_background_detection_job(client, env):
    r = client.post("/api/detections", headers=H, json={"dataset_id": env["ds2"]["id"], "background": True})
    assert r.status_code == 201
    job = wait_job(client, r.json()["job"]["id"])
    assert job["status"] == "succeeded", job.get("error")
    stages = [s["stage"] for s in job["progress"]]
    assert stages and all(s["status"] == "done" for s in job["progress"])
    run_id = job["result"]["run_id"]
    assert client.get(f"/api/detections/{run_id}", headers=H).json()["n_records"] == env["run"]["n_records"]
    assert any(j["id"] == job["id"] for j in client.get("/api/jobs?kind=detection", headers=H).json())
    client.delete(f"/api/detections/{run_id}", headers=H)


def test_failed_background_job_reports_the_error(client, env):
    r = client.post("/api/detections", headers=H,
                    json={"dataset_id": env["ds2"]["id"], "background": True, "model_version": "does-not-exist"})
    if r.status_code == 404:  # validated up front: also acceptable
        return
    job = wait_job(client, r.json()["job"]["id"])
    assert job["status"] == "failed" and job["error"]


# ------------------------------------------------------------------ deletion

def test_deleting_a_dataset_removes_its_runs(client, env):
    extra = client.post("/api/datasets/sample", headers=H, json={"n_users": 10, "days": 8, "seed": 3, "name": "to-delete"}).json()["dataset"]
    run = client.post("/api/detections", headers=H, json={"dataset_id": extra["id"]}).json()
    assert client.delete(f"/api/datasets/{extra['id']}", headers=H).status_code == 204
    assert client.get(f"/api/datasets/{extra['id']}", headers=H).status_code == 404
    assert client.get(f"/api/detections/{run['id']}", headers=H).status_code == 404
    assert client.delete(f"/api/datasets/{extra['id']}", headers=H).status_code == 404


def test_run_dashboard_is_built_once_stored_and_removed_with_the_run(client, env, monkeypatch):
    """A run's results never change, so its Overview data is computed when the run is stored and then read back."""
    import json

    from app.core import db
    from app.services import analytics
    extra = client.post("/api/datasets/sample", headers=H, json={"n_users": 10, "days": 8, "seed": 5, "name": "dash"}).json()["dataset"]
    run = client.post("/api/detections", headers=H, json={"dataset_id": extra["id"]}).json()
    with db.session() as conn:
        stored = conn.execute("SELECT version, payload FROM run_dashboards WHERE run_id = ?", (run["id"],)).fetchone()
    assert stored is not None and stored["version"] == analytics.DASHBOARD_VERSION   # built when the run was stored
    fresh = json.loads(json.dumps(analytics.build_dashboard(run["id"]), default=str))
    assert json.loads(stored["payload"]) == fresh                                    # the stored copy is the real thing

    def fail(_run_id):
        raise AssertionError("the dashboard was rebuilt although a stored copy exists")
    monkeypatch.setattr(analytics, "build_dashboard", fail)
    served = client.get(f"/api/detections/{run['id']}/dashboard", headers=H)
    assert served.status_code == 200 and served.json() == fresh
    monkeypatch.undo()

    with db.session() as conn:   # a copy written by another version of the code is rebuilt, not served
        conn.execute("UPDATE run_dashboards SET version = ?, payload = ? WHERE run_id = ?",
                     (analytics.DASHBOARD_VERSION + 1, json.dumps({"stale": True}), run["id"]))
    assert client.get(f"/api/detections/{run['id']}/dashboard", headers=H).json() == fresh

    assert client.delete(f"/api/datasets/{extra['id']}", headers=H).status_code == 204
    with db.session() as conn:
        assert conn.execute("SELECT COUNT(*) FROM run_dashboards WHERE run_id = ?", (run["id"],)).fetchone()[0] == 0
    assert client.get(f"/api/detections/{run['id']}/dashboard", headers=H).status_code == 404


def test_model_details_do_not_load_the_model(client, env, monkeypatch):
    """The model page needs metadata.json only; unpickling every user's baseline for it took 51 s on real data."""
    from app.services import runs
    expected = client.get(f"/api/models/{env['version']}", headers=H).json()["metadata"]
    with runs._cache_lock:
        runs._bundle_cache.clear()

    def fail(_version):
        raise AssertionError("the model bundle was loaded to read its metadata")
    monkeypatch.setattr(runs, "load_bundle", fail)
    got = client.get(f"/api/models/{env['version']}", headers=H)
    assert got.status_code == 200 and got.json()["metadata"] == expected
    assert client.get(f"/api/models/{env['version']}/evaluation", headers=H).status_code == 200


def test_summary_counts_the_stored_login_records(client, env):
    from app.core import db
    with db.session() as conn:
        real = conn.execute("SELECT COUNT(*) FROM login_records").fetchone()[0]
    assert client.get("/api/summary", headers=H).json()["counts"]["login_records"] == real


def test_unknown_api_paths_answer_json_404(client):
    """A mistyped /api address must give API clients a JSON error, not the dashboard's HTML "page not found"."""
    for method, url in (("GET", "/api/nonexistent"), ("GET", "/api/models/v1/nope/deeper"), ("POST", "/api/runs"),
                        ("DELETE", "/api/whatever")):
        r = client.request(method, url, headers=H)
        assert r.status_code == 404, (method, url)
        assert r.headers["content-type"].startswith("application/json"), (method, url)
        assert r.json()["detail"] == "Not found", (method, url)
        assert r.json()["request_id"]
        # without credentials it is 401 like every real route, so callers cannot probe which addresses exist
        anon = client.request(method, url)
        assert anon.status_code == 401, (method, url)
        assert anon.headers["content-type"].startswith("application/json"), (method, url)
    # existing routes are untouched
    assert client.get("/api/summary").status_code == 401
    assert client.get("/api/summary", headers=H).status_code == 200
