"""REST API. Every route under /api needs administrator credentials (app/api/deps.py), except
POST /api/auth/token, which exchanges the administrator API key for a short-lived JWT."""
from __future__ import annotations

import time
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from app.api.deps import check_throttle, record_failure, require_admin
from app.config import TrainingConfig, get_settings
from app.core.security import issue_access_token, pseudonymize_user, verify_admin_key
from app.data import ingestion
from app.data.synthetic import generate_login_dataset
from app.data.validation import DatasetValidationError, ValidationReport
from app.services import accounts, analytics, bundles, jobs, runs

router = APIRouter(prefix="/api", dependencies=[Depends(require_admin)])
auth_router = APIRouter(prefix="/api/auth", tags=["auth"])

UPLOAD_CHUNK = 1024 * 1024


# ============================================================================ auth

class TokenRequest(BaseModel):
    api_key: str = Field(..., min_length=1, max_length=512, description="Administrator API key")


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 - the OAuth2 token type, not a secret
    expires_in: int = Field(..., description="Seconds until the token expires")
    expires_at: int = Field(..., description="Expiry as a Unix timestamp")


@auth_router.post("/token", response_model=TokenResponse, summary="Exchange the administrator API key for an access token")
def issue_token(body: TokenRequest, request: Request) -> TokenResponse:
    check_throttle(request)
    if not verify_admin_key(body.api_key):
        record_failure(request)
        raise HTTPException(401, detail="That administrator API key is not valid.", headers={"WWW-Authenticate": "Bearer"})
    token, exp = issue_access_token()
    return TokenResponse(access_token=token, expires_in=max(0, exp - int(time.time())), expires_at=exp)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=1, max_length=254)
    password: str = Field(..., min_length=1, max_length=accounts.MAX_PASSWORD)


class LoginResponse(TokenResponse):
    account: Dict[str, Any]


@auth_router.post("/login", response_model=LoginResponse, summary="Sign in with an email and password")
def login(body: LoginRequest, request: Request) -> LoginResponse:
    check_throttle(request)
    account = accounts.authenticate(body.email, body.password)
    if account is None:
        record_failure(request)
        raise HTTPException(401, detail="Email or password is incorrect.", headers={"WWW-Authenticate": "Bearer"})
    if account.get("disabled"):
        raise HTTPException(403, detail="This account is disabled. Ask another administrator to enable it.")
    tv = account.pop("token_version")
    token, exp = issue_access_token(accounts.subject(account["id"]), tv)
    return LoginResponse(access_token=token, expires_in=max(0, exp - int(time.time())), expires_at=exp, account=account)


# ============================================================================ accounts (NFR 9.3)

def _actor(principal: Dict[str, Any]) -> Optional[int]:
    return principal["account"]["id"] if principal.get("kind") == "account" else None


@router.get("/me", tags=["accounts"], summary="Who is signed in")
def me(principal: Dict[str, Any] = Depends(require_admin)) -> Dict[str, Any]:
    return {"kind": principal["kind"], "account": principal.get("account")}


class PasswordChange(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=accounts.MAX_PASSWORD)
    new_password: str = Field(..., min_length=1, max_length=accounts.MAX_PASSWORD)


@router.post("/me/password", tags=["accounts"], response_model=LoginResponse,
             summary="Change your own password (ends your other sessions; returns a fresh token for this one)")
def change_my_password(body: PasswordChange, principal: Dict[str, Any] = Depends(require_admin)) -> LoginResponse:
    account_id = _actor(principal)
    if account_id is None:
        raise HTTPException(400, detail="Signed in with the API key, which has no password. Use an account.")
    account = accounts.change_own_password(account_id, body.current_password, body.new_password)
    tv = account.pop("token_version")
    token, exp = issue_access_token(accounts.subject(account_id), tv)
    return LoginResponse(access_token=token, expires_in=max(0, exp - int(time.time())), expires_at=exp, account=account)


@router.get("/accounts", tags=["accounts"], summary="Accounts that can sign in")
def list_accounts() -> list:
    return accounts.list_accounts()


class AccountCreate(BaseModel):
    email: str = Field(..., max_length=254)
    name: str = Field(..., max_length=80)
    password: str = Field(..., max_length=accounts.MAX_PASSWORD, description=f"At least {accounts.MIN_PASSWORD} characters")


@router.post("/accounts", status_code=201, tags=["accounts"], summary="Add an account (an administrator)")
def create_account(body: AccountCreate) -> Dict[str, Any]:
    return accounts.create_account(body.email, body.name, body.password)


class AccountUpdate(BaseModel):
    name: Optional[str] = Field(None, max_length=80)
    active: Optional[bool] = None
    password: Optional[str] = Field(None, max_length=accounts.MAX_PASSWORD, description="Reset to this password")


@router.patch("/accounts/{account_id}", tags=["accounts"],
              summary="Rename, enable / disable, or reset the password (disable and reset end that account's sessions)")
def update_account(account_id: int, body: AccountUpdate, principal: Dict[str, Any] = Depends(require_admin)) -> Dict[str, Any]:
    return accounts.update_account(account_id, _actor(principal), name=body.name, active=body.active, password=body.password)


# ============================================================================ system

@router.get("/summary", tags=["system"], summary="Counts, active model and latest run (dashboard shell)")
def system_summary() -> Dict[str, Any]:
    out = runs.summary()
    out["jobs_running"] = jobs.running()
    return out


# ============================================================================ datasets (FR-01, FR-02)

@router.post("/datasets", status_code=201, tags=["datasets"], summary="Upload and validate a login CSV")
async def upload_dataset(file: UploadFile = File(...), name: Optional[str] = Form(None)) -> Dict[str, Any]:
    limit = get_settings().max_upload_mb * 1024 * 1024
    buf = bytearray()
    while chunk := await file.read(UPLOAD_CHUNK):
        buf.extend(chunk)
        if len(buf) > limit:
            rep = ValidationReport()
            rep.error(f"File is larger than the {get_settings().max_upload_mb} MB limit.")
            raise DatasetValidationError(rep)
    from starlette.concurrency import run_in_threadpool
    ds = await run_in_threadpool(ingestion.ingest_csv, bytes(buf), file.filename, name)
    return {"dataset": ds, "message": f"Dataset accepted: {ds['n_rows']} valid login records stored."}


@router.post("/datasets/validate", tags=["datasets"], summary="Validate a CSV without storing it")
async def validate_only(file: UploadFile = File(...)) -> Dict[str, Any]:
    from app.data.validation import read_csv_bytes, validate_and_clean
    content = await file.read()
    raw, rep = read_csv_bytes(content, file.filename, get_settings().max_upload_mb)
    if raw is None:
        raise DatasetValidationError(rep)
    _, rep = validate_and_clean(raw, get_settings().min_valid_rows, rep)
    return rep.to_dict()


class SampleRequest(BaseModel):
    n_users: int = Field(150, ge=5, le=5000)
    days: int = Field(90, ge=7, le=730)
    anomaly_rate: float = Field(0.03, gt=0, lt=0.3)
    seed: int = Field(7, description="Fixes the simulated user population")
    event_seed: Optional[int] = Field(None, description="Different value + later start = a future period of the same users")
    start: str = Field("2026-01-05", pattern=r"^\d{4}-\d{2}-\d{2}$")
    name: Optional[str] = Field(None, max_length=120)


@router.post("/datasets/sample", status_code=201, tags=["datasets"], summary="Generate and store a labelled synthetic dataset")
def create_sample(req: SampleRequest) -> Dict[str, Any]:
    df = generate_login_dataset(req.n_users, req.days, req.anomaly_rate, start=req.start, seed=req.seed, event_seed=req.event_seed)
    content = df.to_csv(index=False).encode()
    name = req.name or f"synthetic-{req.n_users}u-{req.days}d-seed{req.seed}"
    ds = ingestion.ingest_csv(content, f"{name}.csv", name)
    return {"dataset": ds, "message": f"Synthetic dataset generated: {ds['n_rows']} records."}


@router.get("/datasets/sample.csv", tags=["datasets"], summary="Download a synthetic CSV (for testing uploads)")
def download_sample(n_users: int = Query(50, ge=5, le=5000), days: int = Query(60, ge=7, le=730), seed: int = 7) -> Response:
    df = generate_login_dataset(n_users, days, seed=seed)
    return Response(df.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="sample_logins_{n_users}u_{days}d.csv"'})


@router.get("/datasets", tags=["datasets"])
def list_datasets():
    return ingestion.list_datasets()


@router.get("/datasets/{dataset_id}", tags=["datasets"])
def get_dataset(dataset_id: int):
    ds = ingestion.get_dataset(dataset_id)
    if ds is None:
        raise HTTPException(404, f"dataset {dataset_id} not found")
    return ds


@router.get("/datasets/{dataset_id}/records", tags=["datasets"], summary="Browse stored (pseudonymised) records")
def dataset_records(dataset_id: int, limit: int = Query(50, ge=1, le=1000), offset: int = Query(0, ge=0)):
    if ingestion.get_dataset(dataset_id) is None:
        raise HTTPException(404, f"dataset {dataset_id} not found")
    return ingestion.page_records(dataset_id, limit, offset)


@router.delete("/datasets/{dataset_id}", status_code=204, tags=["datasets"])
def delete_dataset(dataset_id: int):
    if not ingestion.delete_dataset(dataset_id):
        raise HTTPException(404, f"dataset {dataset_id} not found")
    return Response(status_code=204)


# ============================================================================ models (FR-05..FR-07, FR-10)

class TrainRequest(BaseModel):
    dataset_id: int
    config: TrainingConfig = Field(default_factory=TrainingConfig)
    activate: bool = True
    background: bool = False


@router.post("/models/train", tags=["models"],
             summary="Train a model (hybrid, Isolation Forest only or Autoencoder only) and evaluate it on the test split")
def train_model(req: TrainRequest):
    if ingestion.get_dataset(req.dataset_id) is None:
        raise HTTPException(404, f"dataset {req.dataset_id} not found")
    if req.background:
        if jobs.running("training"):
            raise HTTPException(409, "a training job is already running; wait for it to finish")
        job = jobs.submit(
            "training",
            lambda progress: _training_job_result(runs.train_on_dataset(req.dataset_id, req.config, req.activate, progress)),
            params={"dataset_id": req.dataset_id, "activate": req.activate},
        )
        return {"job": job}
    return runs.train_on_dataset(req.dataset_id, req.config, req.activate)


def _training_job_result(out: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the stored job result small: identifiers + headline numbers."""
    model = out["model"]
    return {"model_version": model["version"], "training_run_id": out["training_run_id"],
            "alpha": model["summary"].get("alpha"), "threshold": model["summary"].get("threshold"),
            "fusion_improvement": model["summary"].get("fusion_improvement")}


@router.get("/models/default-config", tags=["models"], summary="Default (documented) training configuration")
def default_config() -> TrainingConfig:
    return TrainingConfig()


@router.get("/models", tags=["models"])
def list_models():
    return runs.list_models()


@router.get("/models/{version}", tags=["models"], summary="Model registry entry + full metadata")
def get_model(version: str):
    model = runs.get_model(version)
    model["metadata"] = runs.get_model_metadata(version)
    return model


@router.get("/models/{version}/evaluation", tags=["models"], summary="Model comparison on the test split (FR-10)")
def model_evaluation(version: str):
    md = runs.get_model_metadata(version)
    return {
        "version": version,
        "comparison_test": md["comparison_test"],
        "fusion_improvement": md["fusion_improvement"],
        "per_split": md["evaluation"],
        "fusion": md["fusion"],
        "split": md["split"],
    }


@router.post("/models/{version}/activate", tags=["models"])
def activate(version: str):
    return runs.activate_model(version)


@router.delete("/models/{version}", status_code=204, tags=["models"])
def delete_model(version: str):
    runs.delete_model(version)
    return Response(status_code=204)


@router.get("/models/{version}/log", tags=["models"], summary="Training log (stages, autoencoder epochs, final metrics)")
def model_log(version: str):
    runs.get_model(version)
    path = get_settings().models_dir / version / "training.log"
    if not path.exists():
        raise HTTPException(404, f"model {version} has no training log (it was trained before training logs were kept)")
    return PlainTextResponse(path.read_text(), headers={"Content-Disposition": f'attachment; filename="{version}-training.log"'})


@router.get("/models/{version}/export", tags=["models"],
            summary="Download the model as a zip: model files, report, training log, README and checksums")
def export_model(version: str):
    data, filename = bundles.export_model(version)
    return Response(data, media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.post("/models/import", tags=["models"], summary="Import a model zip exported by this application (inactive)")
async def import_model(file: UploadFile = File(...)) -> Dict[str, Any]:
    limit = get_settings().max_upload_mb * 1024 * 1024
    buf = bytearray()
    while chunk := await file.read(UPLOAD_CHUNK):
        buf.extend(chunk)
        if len(buf) > limit:
            raise HTTPException(413, f"The bundle is larger than the {get_settings().max_upload_mb} MB upload limit.")
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(bundles.import_model, bytes(buf))


@router.get("/models/{version}/report", tags=["reports"], summary="Markdown evaluation report")
def model_report(version: str):
    runs.get_model(version)
    path = get_settings().reports_dir / version / "report.md"
    if not path.exists():
        raise HTTPException(404, "report not generated for this model")
    return PlainTextResponse(path.read_text(), media_type="text/markdown")


@router.get("/models/{version}/charts", tags=["reports"], summary="Chart files this model's report actually has")
def model_report_charts(version: str):
    """Which charts exist depends on the model (a single detector has no α search, no ground truth means no PR curve),
    so the dashboard lists what is on disk instead of a fixed set of names."""
    runs.get_model(version)
    base = get_settings().reports_dir / version
    return {"charts": sorted(p.name for p in base.glob("*.png") if p.is_file()) if base.is_dir() else []}


@router.get("/models/{version}/report/{filename}", tags=["reports"], summary="Report chart (PNG)")
def model_report_asset(version: str, filename: str):
    runs.get_model(version)
    base = (get_settings().reports_dir / version).resolve()
    path = (base / filename).resolve()
    if path.parent != base or path.suffix not in (".png", ".json", ".md") or not path.exists():
        raise HTTPException(404, "file not found")
    return FileResponse(path)


# ============================================================================ behavioural baselines (FR-04)

@router.get("/models/{version}/users", tags=["users"], summary="Per-user baselines known to a model")
def model_users(
    version: str,
    q: Optional[str] = Query(None, max_length=64, description="Filter by (part of) the user token"),
    history_status: Optional[Literal["established", "insufficient"]] = None,
    limit: int = Query(100, ge=1, le=10000),
    offset: int = Query(0, ge=0),
):
    runs.get_model(version)
    users = runs.get_bundle(version).extractor.users_overview()
    if q:
        users = [u for u in users if q.lower() in u["user_token"].lower()]
    if history_status:
        users = [u for u in users if u["history_status"] == history_status]
    return {"total": len(users), "items": users[offset: offset + limit]}


@router.get("/models/{version}/users/{user_token}", tags=["users"], summary="Behavioural baseline of one user")
def user_profile(version: str, user_token: str):
    runs.get_model(version)
    profile = runs.get_bundle(version).extractor.user_profile(user_token)
    if profile is None:
        raise HTTPException(404, "user not known to this model")
    return profile


class LookupRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=256)


@router.post("/users/lookup", tags=["users"], summary="Translate a real user ID into its pseudonymous token")
def lookup_user(req: LookupRequest):
    return {"user_token": pseudonymize_user(req.user_id)}


# ============================================================================ detection (FR-08, FR-09)

class DetectRequest(BaseModel):
    dataset_id: int
    model_version: Optional[str] = Field(None, description="Defaults to the active model")
    alpha: Optional[float] = Field(None, ge=0, le=1, description="Override the tuned IF weight")
    threshold: Optional[float] = Field(None, ge=0, le=1, description="Override the tuned hybrid threshold")
    use_history: bool = Field(True, description="Continue from the model's learned user baselines")
    background: bool = Field(False, description="Return a job immediately and score in the background")


@router.post("/detections", status_code=201, tags=["detection"], summary="Score a dataset with a trained model")
def run_detection(req: DetectRequest):
    if ingestion.get_dataset(req.dataset_id) is None:
        raise HTTPException(404, f"dataset {req.dataset_id} not found")
    args = (req.dataset_id, req.model_version, req.alpha, req.threshold, req.use_history)
    if req.background:
        job = jobs.submit("detection", lambda progress: {"run_id": runs.detect_on_dataset(*args, progress=progress)["id"]},
                          params=req.model_dump())
        return {"job": job}
    return runs.detect_on_dataset(*args)


@router.get("/detections", tags=["detection"])
def list_detections(dataset_id: Optional[int] = None):
    return runs.list_runs(dataset_id)


@router.get("/detections/{run_id}", tags=["detection"])
def get_detection(run_id: int):
    return runs.get_run(run_id)


@router.delete("/detections/{run_id}", status_code=204, tags=["detection"])
def delete_detection(run_id: int):
    runs.delete_run(run_id)
    return Response(status_code=204)


@router.get("/detections/{run_id}/dashboard", tags=["dashboard"], summary="All dashboard data for one run")
def detection_dashboard(run_id: int):
    return analytics.dashboard(run_id)


@router.get("/detections/{run_id}/results", tags=["detection"], summary="Detection results with filters")
def detection_results(
    run_id: int,
    classification: Optional[Literal["suspicious", "review", "normal"]] = None,
    user_token: Optional[str] = None,
    split: Optional[Literal["train", "validation", "test"]] = None,
    history_status: Optional[Literal["established", "insufficient"]] = None,
    min_score: Optional[float] = Query(None, ge=0, le=1),
    sort: Literal["score_desc", "score_asc", "time_desc", "time_asc"] = "score_desc",
    search: Optional[str] = Query(None, max_length=64, description="Part of a user token or masked IP"),
    limit: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    return analytics.query_results(run_id, classification, user_token, split, min_score, history_status, sort, limit,
                                   offset, search)


@router.get("/detections/{run_id}/results/{record_id}", tags=["detection"], summary="One scored login with explanation")
def detection_result(run_id: int, record_id: int):
    return analytics.get_result(run_id, record_id)


@router.get("/detections/{run_id}/export.csv", tags=["reports"], summary="Suspicious login report (CSV)")
def export(run_id: int, only_suspicious: bool = True,
           classification: Optional[Literal["suspicious", "review", "normal"]] = None):
    runs.get_run(run_id)
    return Response(analytics.export_csv(run_id, only_suspicious, classification), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="detection_{run_id}.csv"'})


# ============================================================================ jobs

@router.get("/jobs", tags=["jobs"])
def list_jobs(kind: Optional[Literal["training", "detection"]] = None, limit: int = Query(20, ge=1, le=200)):
    return jobs.all_jobs(limit, kind)


@router.get("/jobs/{job_id}", tags=["jobs"])
def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job
