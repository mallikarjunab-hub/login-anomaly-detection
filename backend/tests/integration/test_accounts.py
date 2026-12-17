"""Email + password sign-in and account management (app/services/accounts.py, POST /api/auth/login, /api/accounts)."""
import time

import jwt
import pytest
from fastapi.testclient import TestClient

from app.core import security
from app.services import accounts
from tests.conftest import API_KEY

KEY = {"X-API-Key": API_KEY}
PW = "correct-horse-battery"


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


def _email(tag: str) -> str:
    return f"{tag}-{time.time_ns()}@example.com"


def _login(client, email, password=PW):
    return client.post("/api/auth/login", json={"email": email, "password": password})


def _bearer(r):
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture()
def person(client):
    email = _email("priya")
    r = client.post("/api/accounts", headers=KEY, json={"email": email, "name": "Priya Sharma", "password": PW})
    assert r.status_code == 201, r.text
    return r.json()


def test_password_hashes_are_salted_scrypt_and_verify():
    h1, h2 = security.hash_password(PW), security.hash_password(PW)
    assert h1 != h2 and h1.startswith("scrypt$") and PW not in h1          # salted, never the plain password
    assert security.verify_password(PW, h1) and not security.verify_password(PW + "x", h1)
    assert not security.verify_password(PW, None) and not security.verify_password(PW, "garbage")


def test_sign_in_with_email_and_password(client, person):
    r = _login(client, person["email"].upper())                           # email is case-insensitive
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["account"]["email"] == person["email"] and "password_hash" not in body["account"]
    me = client.get("/api/me", headers=_bearer(r)).json()
    assert me["kind"] == "account" and me["account"]["name"] == "Priya Sharma"
    assert client.get("/api/summary", headers=_bearer(r)).status_code == 200
    listed = next(a for a in client.get("/api/accounts", headers=KEY).json() if a["id"] == person["id"])
    assert listed["last_login_at"] is not None


@pytest.mark.parametrize("email,password", [("nobody@example.com", PW), (None, "wrong-password-1")])
def test_wrong_email_or_password_gives_one_generic_401(client, person, email, password):
    r = _login(client, email or person["email"], password)
    assert r.status_code == 401
    assert r.json()["detail"] == "Email or password is incorrect."         # does not say which one was wrong


def test_repeated_wrong_passwords_are_throttled(client, person):
    from app.api.deps import MAX_FAILURES
    for _ in range(MAX_FAILURES):
        assert _login(client, person["email"], "wrong-password-1").status_code == 401
    r = _login(client, person["email"])                                    # even the right password now waits
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_disabling_an_account_ends_its_sessions_and_blocks_sign_in(client, person):
    session = _bearer(_login(client, person["email"]))
    r = client.patch(f"/api/accounts/{person['id']}", headers=KEY, json={"active": False})
    assert r.status_code == 200 and r.json()["active"] is False
    assert client.get("/api/summary", headers=session).status_code == 401  # the old token stopped working
    r = _login(client, person["email"])
    assert r.status_code == 403 and "disabled" in r.json()["detail"]
    client.patch(f"/api/accounts/{person['id']}", headers=KEY, json={"active": True})
    assert _login(client, person["email"]).status_code == 200


def test_admin_password_reset_ends_sessions(client, person):
    session = _bearer(_login(client, person["email"]))
    assert client.patch(f"/api/accounts/{person['id']}", headers=KEY, json={"password": "a-brand-new-pass"}).status_code == 200
    assert client.get("/api/summary", headers=session).status_code == 401
    assert _login(client, person["email"]).status_code == 401
    assert _login(client, person["email"], "a-brand-new-pass").status_code == 200


def test_change_own_password_keeps_this_session_and_ends_the_others(client, person):
    first, second = _login(client, person["email"]), _login(client, person["email"])
    r = client.post("/api/me/password", headers=_bearer(first), json={"current_password": "not-the-current", "new_password": "another-pass-1"})
    assert r.status_code == 422 and "current password" in r.json()["detail"]
    r = client.post("/api/me/password", headers=_bearer(first), json={"current_password": PW, "new_password": "another-pass-1"})
    assert r.status_code == 200, r.text
    assert client.get("/api/summary", headers=_bearer(r)).status_code == 200     # the fresh token returned works
    assert client.get("/api/summary", headers=_bearer(second)).status_code == 401  # other sessions ended
    assert client.post("/api/me/password", headers=KEY, json={"current_password": "x", "new_password": "y" * 12}).status_code == 400


def test_nobody_can_disable_themselves_or_the_last_active_account(client, person):
    own = _bearer(_login(client, person["email"]))
    r = client.patch(f"/api/accounts/{person['id']}", headers=own, json={"active": False})
    assert r.status_code == 422 and "your own account" in r.json()["detail"]
    others = [a for a in client.get("/api/accounts", headers=KEY).json() if a["active"] and a["id"] != person["id"]]
    for a in others:                                                       # leave this one as the only active account
        client.patch(f"/api/accounts/{a['id']}", headers=KEY, json={"active": False})
    r = client.patch(f"/api/accounts/{person['id']}", headers=KEY, json={"active": False})
    assert r.status_code == 422 and "last active account" in r.json()["detail"]
    for a in others:
        client.patch(f"/api/accounts/{a['id']}", headers=KEY, json={"active": True})


@pytest.mark.parametrize("body,fragment", [
    ({"email": "not-an-email", "name": "X", "password": PW}, "valid email"),
    ({"email": "a@example.com", "name": "  ", "password": PW}, "name"),
    ({"email": "a@example.com", "name": "X", "password": "short"}, "at least 10"),
    ({"email": "a@example.com", "name": "X", "password": " " * 12}, "only spaces"),
])
def test_invalid_accounts_are_rejected_with_reasons(client, body, fragment):
    r = client.post("/api/accounts", headers=KEY, json=body)
    assert r.status_code == 422 and fragment in r.json()["detail"]


def test_duplicate_email_is_a_409(client, person):
    r = client.post("/api/accounts", headers=KEY, json={"email": person["email"].upper(), "name": "Again", "password": PW})
    assert r.status_code == 409


def test_account_routes_need_credentials(client, person):
    assert client.get("/api/accounts").status_code == 401
    assert client.post("/api/accounts", json={"email": _email("x"), "name": "X", "password": PW}).status_code == 401
    assert client.patch(f"/api/accounts/{person['id']}", json={"active": False}).status_code == 401
    assert client.get("/api/me").status_code == 401


def test_forged_or_stale_account_tokens_are_refused(client, person):
    now = int(time.time())
    base = {"iss": security.JWT_ISSUER, "sub": accounts.subject(person["id"]), "role": "admin", "iat": now, "nbf": now, "exp": now + 600}
    good = jwt.encode({**base, "tv": accounts.token_version(person["id"])}, security.jwt_secret(), algorithm="HS256")
    assert client.get("/api/summary", headers={"Authorization": f"Bearer {good}"}).status_code == 200
    for claims, key in [({**base, "tv": 999}, security.jwt_secret()),                    # stale token_version
                        ({**base}, security.jwt_secret()),                                # no token_version
                        ({**base, "tv": 0, "sub": "account:999999"}, security.jwt_secret()),  # no such account
                        ({**base, "tv": 0}, "not-the-server-secret-but-32-bytes-long")]:                     # wrong signature
        bad = jwt.encode(claims, key, algorithm="HS256")
        assert client.get("/api/summary", headers={"Authorization": f"Bearer {bad}"}).status_code == 401


def test_health_says_whether_accounts_exist_without_listing_them(client, person):
    body = client.get("/health").json()
    assert body["accounts_configured"] is True and person["email"] not in str(body)
    # limits are the server's real settings (the dashboard reads them instead of keeping its own copies)
    from app.config import get_settings
    assert body["limits"] == {"max_upload_mb": get_settings().max_upload_mb, "min_password_length": accounts.MIN_PASSWORD}


def test_api_key_still_works_for_scripts(client):
    assert client.get("/api/summary", headers=KEY).status_code == 200
    assert client.post("/api/auth/token", json={"api_key": API_KEY}).status_code == 200
    assert client.get("/api/me", headers=KEY).json() == {"kind": "api_key", "account": None}
