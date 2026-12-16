"""FastAPI application entry point.

Run (from backend/):  uvicorn app.main:app --reload
Docs:                 http://127.0.0.1:8000/docs
Dashboard:            the Next.js build in frontend/out is served at / when present
                      (during development run `npm run dev` in frontend/ instead).
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api.deps import require_admin
from app.api.routes import auth_router, router
from app.config import PROJECT_ROOT, get_settings
from app.core import db
from app.core.security import admin_api_key
from app.data.validation import DatasetValidationError
from app.pipeline.training import TrainingError
from app.services import accounts, jobs
from app.services.runs import Conflict, InvalidRequest, NotFound, active_model_version

logging.basicConfig(level=os.environ.get("LAD_LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")
access_log = logging.getLogger("app.access")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "geolocation=(), camera=(), microphone=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}
# Next.js static export inlines small bootstrap scripts, hence 'unsafe-inline' for scripts on the dashboard only.
DASHBOARD_CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                 "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
                 "base-uri 'self'; form-action 'self'")
API_CSP = "default-src 'none'; frame-ancestors 'none'"


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    db.init_db()
    admin_api_key()  # make sure a key exists (generated on first start if not configured)
    interrupted = jobs.mark_interrupted()
    if interrupted:
        log.warning("%d background job(s) were interrupted by the previous shutdown", interrupted)
    log.info("database: %s | artifacts: %s", settings.db_path, settings.artifacts_dir)
    yield


app = FastAPI(
    title="Login Anomaly Detection API",
    description=(
        "Hybrid Isolation Forest + Autoencoder framework for detecting abnormal user login behaviour "
        "through context-aware access-pattern analysis. All `/api` routes require the `X-API-Key` header."
    ),
    version=__version__,
    lifespan=lifespan,
)

_cors = [o.strip() for o in os.environ.get("LAD_CORS_ORIGINS", "").split(",") if o.strip()]
if _cors:  # e.g. LAD_CORS_ORIGINS=http://localhost:3000 when the Next.js dev server calls the API directly
    app.add_middleware(CORSMiddleware, allow_origins=_cors, allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["X-Request-ID"])


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Request id, access log line and security headers on every response."""
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
    request.state.request_id = rid
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = rid
    for k, v in SECURITY_HEADERS.items():
        response.headers.setdefault(k, v)
    is_api = request.url.path.startswith(("/api", "/health"))
    if request.url.path not in ("/docs", "/redoc") and not request.url.path.startswith("/docs"):
        response.headers.setdefault("Content-Security-Policy", API_CSP if is_api else DASHBOARD_CSP)
    if is_api:
        response.headers.setdefault("Cache-Control", "no-store")
        access_log.info("%s %s -> %s %.0fms rid=%s", request.method, request.url.path, response.status_code, ms, rid)
    return response


def _error(request: Request, status_code: int, content: dict, headers: Optional[dict] = None) -> JSONResponse:
    content.setdefault("request_id", getattr(request.state, "request_id", None))
    return JSONResponse(status_code=status_code, content=content, headers=headers)


@app.exception_handler(DatasetValidationError)
async def _validation_error(request: Request, exc: DatasetValidationError):
    return _error(request, 422, {"detail": "Dataset rejected", "errors": exc.report.errors, "report": exc.report.to_dict()})


@app.exception_handler(NotFound)
async def _not_found(request: Request, exc: NotFound):
    return _error(request, 404, {"detail": str(exc)})


@app.exception_handler(TrainingError)
async def _training_error(request: Request, exc: TrainingError):
    return _error(request, 409, {"detail": str(exc)})


@app.exception_handler(InvalidRequest)
async def _invalid_request(request: Request, exc: InvalidRequest):
    return _error(request, 422, {"detail": str(exc)})


@app.exception_handler(Conflict)
async def _conflict(request: Request, exc: Conflict):
    return _error(request, 409, {"detail": str(exc)})


@app.exception_handler(FileNotFoundError)
async def _missing_artifact(request: Request, exc: FileNotFoundError):
    return _error(request, 404, {"detail": f"artifact missing: {exc}"})


@app.exception_handler(HTTPException)
async def _http_error(request: Request, exc: HTTPException):
    return _error(request, exc.status_code, {"detail": exc.detail}, getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def _request_validation(request: Request, exc: RequestValidationError):
    errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
    return _error(request, 422, {"detail": "Invalid request", "errors": errors})


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    # Never leak internals (paths, SQL, stack traces) to the client; the log has the details.
    log.exception("unhandled error rid=%s", getattr(request.state, "request_id", None))
    return _error(request, 500, {"detail": "Internal server error. Check the server log with this request id."})


@app.get("/health", tags=["system"])
def health():
    ok = db.ping()
    return JSONResponse(status_code=200 if ok else 503, content={
        "status": "ok" if ok else "degraded", "version": __version__, "database": "ok" if ok else "unavailable",
        "active_model": active_model_version() if ok else None,
        "session_minutes": get_settings().jwt_ttl_minutes,
        # lets the sign-in screen explain how to create the first account; reveals no names or emails
        "accounts_configured": accounts.count(active_only=True) > 0 if ok else None,
        # the dashboard shows and pre-checks these; the server is what enforces them
        "limits": {"max_upload_mb": get_settings().max_upload_mb, "min_password_length": accounts.MIN_PASSWORD},
    })


app.include_router(auth_router)
app.include_router(router)


@app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False,
               dependencies=[Depends(require_admin)])
def _unknown_api_path(request: Request, path: str) -> JSONResponse:
    """Registered after every API route, so it only catches /api addresses that do not exist. Without it the
    dashboard's static files below would answer with an HTML "page not found" that API clients cannot parse.
    It needs credentials like every other API route: otherwise 401-versus-404 would tell an anonymous caller
    which addresses exist."""
    return _error(request, 404, {"detail": "Not found"})

# Production dashboard: `npm run build` in frontend/ writes a static export to frontend/out.
_frontend = PROJECT_ROOT / "frontend" / "out"
if _frontend.is_dir():
    app.mount("/", StaticFiles(directory=str(_frontend), html=True), name="frontend")
