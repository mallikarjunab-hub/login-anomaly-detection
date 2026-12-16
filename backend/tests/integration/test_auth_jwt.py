"""JWT sign-in: POST /api/auth/token exchanges the admin key for a short-lived HS256 token (app/api/deps.py)."""
import time

import jwt
import pytest
from fastapi.testclient import TestClient

from app.core import security
from tests.conftest import API_KEY


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _fresh_throttle():
    from app.api.deps import reset_throttle
    reset_throttle()
    yield
    reset_throttle()


def _token(client):
    r = client.post("/api/auth/token", json={"api_key": API_KEY})
    assert r.status_code == 200, r.text
    return r.json()


def _forge(**overrides):
    now = int(time.time())
    claims = {"iss": security.JWT_ISSUER, "sub": "admin", "role": "admin", "iat": now, "nbf": now, "exp": now + 600,
              "jti": "x", "kfp": security._key_fingerprint()}
    claims.update(overrides)
    return jwt.encode(claims, security.jwt_secret(), algorithm="HS256")


def _bearer(t):
    return {"Authorization": f"Bearer {t}"}


def test_token_is_issued_for_the_admin_key_and_opens_the_api(client):
    body = _token(client)
    assert body["token_type"] == "bearer" and 3500 <= body["expires_in"] <= 3600
    claims = jwt.decode(body["access_token"], options={"verify_signature": False})
    assert claims["sub"] == "admin" and claims["role"] == "admin" and claims["exp"] == body["expires_at"]
    assert API_KEY not in body["access_token"]  # the key itself is never inside the token
    assert client.get("/api/summary", headers=_bearer(body["access_token"])).status_code == 200


def test_wrong_key_gets_no_token(client):
    r = client.post("/api/auth/token", json={"api_key": "nope"})
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert client.post("/api/auth/token", json={}).status_code == 422


@pytest.mark.parametrize("token", [
    "not-a-jwt",
    "",
    "PLACEHOLDER_EXPIRED",
    "PLACEHOLDER_OTHER_SECRET",
    "PLACEHOLDER_WRONG_ROLE",
    "PLACEHOLDER_OLD_KEY",
    "PLACEHOLDER_WRONG_ISSUER",
    "PLACEHOLDER_ALG_NONE",
])
def test_bad_tokens_are_rejected(client, token):
    forged = {
        "PLACEHOLDER_EXPIRED": lambda: _forge(iat=int(time.time()) - 7200, nbf=int(time.time()) - 7200, exp=int(time.time()) - 3600),
        "PLACEHOLDER_OTHER_SECRET": lambda: jwt.encode({"iss": security.JWT_ISSUER, "sub": "admin", "role": "admin",
                                                       "iat": int(time.time()), "nbf": int(time.time()),
                                                       "exp": int(time.time()) + 600, "kfp": security._key_fingerprint()},
                                                      "x" * 64, algorithm="HS256"),
        "PLACEHOLDER_WRONG_ROLE": lambda: _forge(role="viewer"),
        "PLACEHOLDER_OLD_KEY": lambda: _forge(kfp="0" * 16),       # issued before the admin key was rotated
        "PLACEHOLDER_WRONG_ISSUER": lambda: _forge(iss="someone-else"),
        "PLACEHOLDER_ALG_NONE": lambda: jwt.encode({"sub": "admin", "role": "admin", "exp": int(time.time()) + 600},
                                                   None, algorithm="none"),
    }
    t = forged[token]() if token in forged else token
    r = client.get("/api/summary", headers=_bearer(t))
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"


def test_tampered_payload_is_rejected(client):
    head, _, sig = _token(client)["access_token"].split(".")
    body = jwt.utils.base64url_encode(b'{"sub":"admin","role":"admin","exp":9999999999}').decode()
    assert client.get("/api/summary", headers=_bearer(f"{head}.{body}.{sig}")).status_code == 401


def test_health_reports_the_configured_session_length(client):
    from app.config import get_settings
    assert client.get("/health").json()["session_minutes"] == get_settings().jwt_ttl_minutes


def test_api_key_header_still_works_for_scripts(client):
    assert client.get("/api/summary", headers={"X-API-Key": API_KEY}).status_code == 200


def test_token_in_query_works_for_download_links(client):
    t = _token(client)["access_token"]
    assert client.get("/api/summary", params={"token": t}).status_code == 200
    assert client.get("/api/summary", params={"token": "bad"}).status_code == 401


def test_failed_sign_ins_are_throttled(client):
    from app.api.deps import MAX_FAILURES
    for _ in range(MAX_FAILURES):
        assert client.post("/api/auth/token", json={"api_key": "wrong"}).status_code == 401
    r = client.post("/api/auth/token", json={"api_key": API_KEY})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
