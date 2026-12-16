"""API dependencies: administrator authentication with failed-attempt throttling (NFR 9.3).

Accepted credentials, in order:
* ``Authorization: Bearer <JWT>`` - what the dashboard sends (from POST /api/auth/login with an email + password,
  or POST /api/auth/token with the API key; 60 min by default). Account tokens stop working as soon as the account
  is disabled or its password changes;
* ``X-API-Key: <admin key>`` - for scripts and the CLI;
* ``?token=<JWT>`` or ``?api_key=<key>`` - only for plain download links that cannot set headers.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, Optional

from fastapi import Header, HTTPException, Query, Request, status

from app.core.security import ACCOUNT_SUBJECT, verify_access_token, verify_admin_key
from app.services.accounts import account_for_claims

MAX_FAILURES = 20          # failed attempts allowed per client ...
FAILURE_WINDOW_SEC = 300   # ... within this many seconds, then HTTP 429 until the window passes

_failures: Dict[str, Deque[float]] = defaultdict(deque)
_lock = threading.Lock()


def _client(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _recent_failures(client: str, now: float) -> Deque[float]:
    q = _failures[client]
    while q and now - q[0] > FAILURE_WINDOW_SEC:
        q.popleft()
    return q


def reset_throttle() -> None:
    with _lock:
        _failures.clear()


def check_throttle(request: Request) -> None:
    """HTTP 429 once a client has too many recent failed attempts."""
    client, now = _client(request), time.monotonic()
    with _lock:
        q = _recent_failures(client, now)
        if len(q) >= MAX_FAILURES:
            retry = int(FAILURE_WINDOW_SEC - (now - q[0])) + 1
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Too many failed authentication attempts; try again later.",
                                headers={"Retry-After": str(retry)})


def record_failure(request: Request) -> None:
    with _lock:
        _recent_failures(_client(request), time.monotonic()).append(time.monotonic())


def _bearer(authorization: Optional[str]) -> Optional[str]:
    if authorization and authorization[:7].lower() == "bearer ":
        return authorization[7:].strip() or None
    return None


def require_admin(
    request: Request,
    authorization: Optional[str] = Header(None, description="Bearer <access token from POST /api/auth/login or /api/auth/token>"),
    x_api_key: Optional[str] = Header(None, description="Administrator API key (scripts / CLI)"),
    api_key: Optional[str] = Query(None, include_in_schema=False, description="Fallback for download links"),
    token: Optional[str] = Query(None, include_in_schema=False, description="Fallback for download links"),
) -> Dict[str, Any]:
    """Who is calling: ``{"kind": "account", "account": {...}}`` or ``{"kind": "api_key"}``; 401 otherwise."""
    check_throttle(request)
    principal: Optional[Dict[str, Any]] = None
    bearer = _bearer(authorization)
    if bearer is not None or not (x_api_key or api_key):
        principal = _from_token(bearer if bearer is not None else token)
    elif verify_admin_key(x_api_key or api_key):
        principal = {"kind": "api_key"}
    if principal is None:
        record_failure(request)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing, invalid or expired credentials: sign in again, or send the administrator API key "
                   "in the X-API-Key header.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.principal = principal
    return principal


def _from_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    claims = verify_access_token(token)
    if claims is None:
        return None
    if not str(claims["sub"]).startswith(ACCOUNT_SUBJECT):
        return {"kind": "api_key"}
    account = account_for_claims(claims)
    return {"kind": "account", "account": account} if account else None
