"""Security helpers (NFR 9.3).

* User identifiers and IP addresses are pseudonymised with a keyed HMAC at
  ingestion time, so the database, model artifacts and reports never contain
  the raw values. Equality is preserved, which is all the features need
  ("is this a new IP for this user?").
* IPs are additionally stored in a masked, human-readable form
  (``203.0.113.x``) for the dashboard.
* People sign in with an email and password (POST /api/auth/login) and get a
  short-lived JWT bound to their account; passwords are kept only as salted
  scrypt hashes. Scripts use the administrator API key, directly or exchanged
  for a JWT (POST /api/auth/token).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import logging
import os
import secrets
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import jwt

from app.config import get_settings

log = logging.getLogger(__name__)


def _read_or_create_secret(path: Path, nbytes: int = 32) -> str:
    if path.exists():
        return path.read_text().strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.token_hex(nbytes)
    # Create with 0600 so other local users cannot read it.
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(value)
    return value


@lru_cache(maxsize=1)
def pseudonym_key() -> bytes:
    env = os.environ.get("LAD_PSEUDONYM_KEY")
    if env:
        return env.encode()
    return _read_or_create_secret(get_settings().secrets_dir / "pseudonym.key").encode()


@lru_cache(maxsize=1)
def admin_api_key() -> str:
    settings = get_settings()
    if settings.admin_api_key:
        return settings.admin_api_key
    path = settings.secrets_dir / "admin_api_key.txt"
    created = not path.exists()
    key = _read_or_create_secret(path, 24)
    if created:
        log.warning("No LAD_ADMIN_API_KEY set; generated one and stored it in %s", path)
    return key


@lru_cache(maxsize=1)
def jwt_secret() -> str:
    """HMAC key for access tokens: LAD_JWT_SECRET, else a random key kept in the secrets folder (0600)."""
    return os.environ.get("LAD_JWT_SECRET") or _read_or_create_secret(get_settings().secrets_dir / "jwt_secret.key", 32)


def reset_caches() -> None:
    pseudonym_key.cache_clear()
    admin_api_key.cache_clear()
    jwt_secret.cache_clear()


JWT_ALGORITHM = "HS256"
JWT_ISSUER = "lad-console"


def _key_fingerprint() -> str:
    """Bound into every token, so rotating the admin key also invalidates the tokens issued with the old one."""
    return hashlib.sha256(admin_api_key().encode()).hexdigest()[:16]


ACCOUNT_SUBJECT = "account:"


def issue_access_token(subject: str = "admin", token_version: Optional[int] = None) -> Tuple[str, int]:
    """Signed HS256 JWT; returns (token, expiry as a Unix timestamp).

    ``subject`` is "admin" for a token obtained with the API key (bound to the key's fingerprint, so rotating the
    key ends those sessions) or "account:<id>" for a person (bound to the account's token_version, so a password
    reset or a disable ends theirs).
    """
    now = int(time.time())
    exp = now + get_settings().jwt_ttl_minutes * 60
    claims: Dict[str, Any] = {"iss": JWT_ISSUER, "sub": subject, "role": "admin", "iat": now, "nbf": now, "exp": exp,
                              "jti": secrets.token_hex(8)}
    if subject.startswith(ACCOUNT_SUBJECT):
        claims["tv"] = int(token_version or 0)
    else:
        claims["kfp"] = _key_fingerprint()
    return jwt.encode(claims, jwt_secret(), algorithm=JWT_ALGORITHM), exp


def verify_access_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    """Claims of a valid, unexpired token signed by this server; None otherwise (never raises).

    For account tokens this checks the signature only: the caller must still confirm that the account exists, is
    active and has the same token_version (app/services/accounts.py).
    """
    if not token:
        return None
    try:
        claims = jwt.decode(token, jwt_secret(), algorithms=[JWT_ALGORITHM], issuer=JWT_ISSUER, leeway=10,
                            options={"require": ["exp", "iat", "nbf", "sub", "iss"]})
    except jwt.PyJWTError:
        return None
    if claims.get("role") != "admin":
        return None
    if str(claims["sub"]).startswith(ACCOUNT_SUBJECT):
        return claims if isinstance(claims.get("tv"), int) else None
    if not hmac.compare_digest(str(claims.get("kfp", "")), _key_fingerprint()):
        return None
    return claims


# ---------------------------------------------------------------------------- passwords
# scrypt from the standard library (memory-hard, OWASP-recommended parameters), so no extra dependency.
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2 ** 14, 8, 1
_SCRYPT_MAXMEM = 64 * 1024 * 1024


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, maxmem=_SCRYPT_MAXMEM, dklen=32)


def hash_password(password: str) -> str:
    """'scrypt$n$r$p$salt$hash' (base64); a fresh random salt every time."""
    salt = secrets.token_bytes(16)
    digest = _scrypt(password, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P)
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${b64(salt)}${b64(digest)}"


def verify_password(password: str, stored: Optional[str]) -> bool:
    """Constant-time check. With no stored hash it still does the full scrypt work, so the response time does not
    reveal whether an email has an account."""
    try:
        algo, n, r, p, salt, digest = (stored or _dummy_hash()).split("$")
        if algo != "scrypt":
            return False
        ok = hmac.compare_digest(_scrypt(password, base64.b64decode(salt), int(n), int(r), int(p)), base64.b64decode(digest))
    except (ValueError, TypeError):
        return False
    return ok and stored is not None


@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    return hash_password(secrets.token_hex(16))


def verify_admin_key(candidate: Optional[str]) -> bool:
    if not candidate:
        return False
    return hmac.compare_digest(candidate.encode(), admin_api_key().encode())


def _token(prefix: str, value: str) -> str:
    digest = hmac.new(pseudonym_key(), f"{prefix}:{value}".encode(), hashlib.sha256).hexdigest()
    return f"{prefix}_{digest[:16]}"


def pseudonymize_user(user_id: str) -> str:
    return _token("u", str(user_id).strip())


def _parse_ip(raw: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Parsed address in canonical form; IPv4-mapped IPv6 (::ffff:a.b.c.d) becomes plain IPv4."""
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def pseudonymize_ip(ip: Optional[str]) -> Optional[str]:
    """Keyed token of the address. Valid addresses are canonicalised first, so every spelling of the same
    address (2001:db8::1 / 2001:0DB8:0:0::1, 10.0.0.1 / ::ffff:10.0.0.1) maps to the same token."""
    if ip is None or str(ip).strip() == "":
        return None
    raw = str(ip).strip()
    addr = _parse_ip(raw)
    return _token("ip", str(addr) if addr is not None else raw.lower())


def mask_ip(ip: Optional[str]) -> Optional[str]:
    """Keep the network part only: IPv4 -> /24, IPv6 -> /48."""
    if ip is None or str(ip).strip() == "":
        return None
    addr = _parse_ip(str(ip).strip())
    if addr is None:
        return "invalid"
    if addr.version == 4:
        return ".".join(str(addr).split(".")[:3] + ["x"])
    net = ipaddress.ip_network(f"{addr}/48", strict=False)
    return f"{net.network_address}/48"


def is_valid_ip(ip: Optional[str]) -> bool:
    try:
        ipaddress.ip_address(str(ip).strip())
        return True
    except ValueError:
        return False
