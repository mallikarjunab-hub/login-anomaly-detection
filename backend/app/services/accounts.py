"""Sign-in accounts (NFR 9.3: "administrative functionality should be restricted").

Every account is an administrator. Rules:
* emails are unique (case-insensitive); passwords are at least ``MIN_PASSWORD`` characters and are stored only as
  salted scrypt hashes;
* a password change, a reset or a disable bumps ``token_version``, which ends every session issued before it;
* nobody can disable their own account, and the last active account cannot be disabled, so the console can never
  lock everyone out.
"""
from __future__ import annotations

import re
import sqlite3
from typing import Any, Dict, List, Optional

from app.core import db
from app.core.security import ACCOUNT_SUBJECT, hash_password, verify_password
from app.services.runs import Conflict, InvalidRequest, NotFound

MIN_PASSWORD = 10
MAX_PASSWORD = 256
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s.]+(\.[^@\s.]+)+$")


def _public(row: sqlite3.Row) -> Dict[str, Any]:
    out = dict(row)
    out["active"] = bool(out["active"])
    return out


def _email(value: str) -> str:
    email = (value or "").strip().lower()
    if len(email) > 254 or not EMAIL_RE.match(email):
        raise InvalidRequest("Enter a valid email address, like name@example.com.")
    return email


def _name(value: str) -> str:
    name = " ".join((value or "").split())
    if not 1 <= len(name) <= 80:
        raise InvalidRequest("Enter a name (1 to 80 characters).")
    return name


def check_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD:
        raise InvalidRequest(f"Use a password of at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        raise InvalidRequest(f"Use a password of at most {MAX_PASSWORD} characters.")
    if not password.strip():
        raise InvalidRequest("The password cannot be only spaces.")
    return password


def count(active_only: bool = False) -> int:
    with db.session() as conn:
        row = (conn.execute("SELECT COUNT(*) FROM accounts WHERE active = 1") if active_only
               else conn.execute("SELECT COUNT(*) FROM accounts")).fetchone()
        return int(row[0])


def list_accounts() -> List[Dict[str, Any]]:
    with db.session() as conn:
        rows = conn.execute("SELECT id, email, name, active, created_at, last_login_at FROM accounts "
                            "ORDER BY active DESC, name COLLATE NOCASE").fetchall()
    return [_public(r) for r in rows]


def get_account(account_id: int) -> Dict[str, Any]:
    with db.session() as conn:
        row = conn.execute("SELECT id, email, name, active, created_at, last_login_at FROM accounts WHERE id = ?",
                           (account_id,)).fetchone()
    if row is None:
        raise NotFound(f"account {account_id} not found")
    return _public(row)


def create_account(email: str, name: str, password: str) -> Dict[str, Any]:
    email, name, password = _email(email), _name(name), check_password(password)
    try:
        with db.session() as conn:
            cur = conn.execute("INSERT INTO accounts (email, name, password_hash, created_at) VALUES (?, ?, ?, ?)",
                               (email, name, hash_password(password), db.utcnow_iso()))
            new_id = int(cur.lastrowid or 0)
    except sqlite3.IntegrityError as exc:
        raise Conflict(f"An account with the email {email} already exists.") from exc
    return get_account(new_id)


def authenticate(email: str, password: str) -> Optional[Dict[str, Any]]:
    """The account for a correct email + password (records the sign-in time); None otherwise.

    The password is checked even for unknown emails and disabled accounts, so timing does not reveal which emails
    exist. A disabled account is reported as ``{"disabled": True}`` only after a correct password.
    """
    with db.session() as conn:
        row = conn.execute("SELECT id, password_hash, active, token_version FROM accounts WHERE email = ?",
                           ((email or "").strip().lower(),)).fetchone()
        ok = verify_password(password or "", row["password_hash"] if row else None)
        if not ok or row is None:
            return None
        if not row["active"]:
            return {"disabled": True}
        conn.execute("UPDATE accounts SET last_login_at = ? WHERE id = ?", (db.utcnow_iso(), row["id"]))
    account = get_account(int(row["id"]))
    account["token_version"] = int(row["token_version"])
    return account


def subject(account_id: int) -> str:
    return f"{ACCOUNT_SUBJECT}{account_id}"


def token_version(account_id: int) -> int:
    with db.session() as conn:
        row = conn.execute("SELECT token_version FROM accounts WHERE id = ?", (account_id,)).fetchone()
    return int(row["token_version"]) if row else 0


def account_for_claims(claims: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The active account a token belongs to, if the token is still current (same token_version)."""
    sub = str(claims.get("sub", ""))
    if not sub.startswith(ACCOUNT_SUBJECT):
        return None
    try:
        account_id = int(sub[len(ACCOUNT_SUBJECT):])
    except ValueError:
        return None
    with db.session() as conn:
        row = conn.execute("SELECT id, email, name, active, created_at, last_login_at, token_version FROM accounts WHERE id = ?",
                           (account_id,)).fetchone()
    if row is None or not row["active"] or int(row["token_version"]) != int(claims.get("tv", -1)):
        return None
    out = _public(row)
    out.pop("token_version", None)
    return out


def update_account(account_id: int, actor_id: Optional[int], name: Optional[str] = None, active: Optional[bool] = None,
                   password: Optional[str] = None) -> Dict[str, Any]:
    """Rename, enable/disable or reset the password of an account (an administrator acting on any account)."""
    current = get_account(account_id)
    new_name = _name(name) if name is not None else None
    change_active = active is not None and bool(active) != current["active"]
    if change_active and not active:
        if actor_id == account_id:
            raise InvalidRequest("You cannot disable your own account. Ask another administrator.")
        if count(active_only=True) <= 1:
            raise InvalidRequest("This is the last active account: enable or add another one first.")
    new_hash = hash_password(check_password(password)) if password is not None else None
    with db.session() as conn:  # one transaction: all requested changes apply, or none
        if new_name is not None:
            conn.execute("UPDATE accounts SET name = ? WHERE id = ?", (new_name, account_id))
        if change_active:
            conn.execute("UPDATE accounts SET active = ?, token_version = token_version + 1 WHERE id = ?",
                         (1 if active else 0, account_id))
        if new_hash is not None:
            conn.execute("UPDATE accounts SET password_hash = ?, token_version = token_version + 1 WHERE id = ?",
                         (new_hash, account_id))
    return get_account(account_id)


def change_own_password(account_id: int, current_password: str, new_password: str) -> Dict[str, Any]:
    """Needs the current password; ends the account's other sessions. Returns the account with its new token_version."""
    with db.session() as conn:
        row = conn.execute("SELECT password_hash FROM accounts WHERE id = ?", (account_id,)).fetchone()
    if row is None:
        raise NotFound(f"account {account_id} not found")
    if not verify_password(current_password or "", row["password_hash"]):
        raise InvalidRequest("Your current password is not correct.")
    if current_password == new_password:
        raise InvalidRequest("Choose a password different from the current one.")
    update_account(account_id, account_id, password=new_password)
    out = get_account(account_id)
    out["token_version"] = token_version(account_id)
    return out
