"""Dataset upload & storage (FR-01, Layer 1).

The raw CSV is validated in memory and never written to disk. Only the
cleaned, pseudonymised records are stored.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from app.config import get_settings
from app.core import db
from app.core.security import mask_ip, pseudonymize_ip, pseudonymize_user
from app.data.validation import DatasetValidationError, read_csv_bytes, validate_and_clean

RECORD_COLUMNS = [
    "id", "row_number", "user_token", "ts", "ip_token", "ip_masked", "location", "device",
    "browser", "login_success", "session_id", "session_duration", "label",
]


def _session_token(value: str) -> Optional[str]:
    token = pseudonymize_ip(value)  # same keyed hash; None for blank values
    return token.replace("ip_", "s_", 1) if token else None


def _if_text(fn: Callable[[str], Any]) -> Callable[[Any], Any]:
    """Apply ``fn`` to strings, map anything else (missing values) to None."""
    return lambda v: fn(v) if isinstance(v, str) else None


def pseudonymize_frame(clean: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "row_number": clean["row_number"].astype(int),
        "user_token": clean["user_id"].map(pseudonymize_user),
        "ts": clean["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "ip_token": clean["ip_address"].map(_if_text(pseudonymize_ip)),
        "ip_masked": clean["ip_address"].map(_if_text(mask_ip)),
        "location": clean["location"],
        "device": clean["device"],
        "browser": clean["browser"],
        "login_success": clean["login_status"],
        "session_id": clean["session_id"].map(_if_text(_session_token)),
        "session_duration": clean["session_duration"],
        "label": clean["label"],
    })
    return out.astype(object).where(out.notna(), None)


def ingest_csv(content: bytes, filename: Optional[str], name: Optional[str] = None) -> Dict[str, Any]:
    """Validate and store an uploaded CSV. Raises DatasetValidationError when the dataset is rejected."""
    settings = get_settings()
    raw, report = read_csv_bytes(content, filename, settings.max_upload_mb)
    if raw is None:
        raise DatasetValidationError(report)
    clean, report = validate_and_clean(raw, settings.min_valid_rows, report)
    return store_dataset(clean, report.to_dict(), name or filename or "dataset", filename)


def store_dataset(clean: pd.DataFrame, report: Dict[str, Any], name: str, filename: Optional[str]) -> Dict[str, Any]:
    records = pseudonymize_frame(clean)
    with db.session() as conn:
        cur = conn.execute(
            """INSERT INTO datasets (name, original_filename, uploaded_at, status, n_rows_raw, n_rows, has_labels,
                                     available_attributes, validation_report, time_start, time_end)
               VALUES (?, ?, ?, 'valid', ?, ?, ?, ?, ?, ?, ?)""",
            (
                name, filename, db.utcnow_iso(), report["rows_raw"], len(records), int(report["has_labels"]),
                json.dumps(report["available_attributes"]), json.dumps(report, default=str),
                report.get("time_start"), report.get("time_end"),
            ),
        )
        dataset_id = cur.lastrowid
        cols = [c for c in RECORD_COLUMNS if c != "id"]
        conn.executemany(
            # column names come from the constant RECORD_COLUMNS; values are bound parameters
            f"INSERT INTO login_records (dataset_id, {', '.join(cols)}) VALUES (?, {', '.join('?' * len(cols))})",  # nosec B608  # noqa: S608
            ([dataset_id, *row] for row in records[cols].itertuples(index=False, name=None)),
        )
    stored = get_dataset(int(dataset_id)) if dataset_id is not None else None
    if stored is None:
        raise RuntimeError("dataset row was not stored")
    return stored


def get_dataset(dataset_id: int) -> Optional[Dict[str, Any]]:
    with db.session() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    d = db.row_to_dict(row, ("available_attributes", "validation_report"))
    if d:
        d["has_labels"] = bool(d["has_labels"])
    return d


def list_datasets() -> List[Dict[str, Any]]:
    with db.session() as conn:
        rows = conn.execute(
            "SELECT id, name, original_filename, uploaded_at, status, n_rows_raw, n_rows, has_labels, "
            "available_attributes, time_start, time_end, "
            "(SELECT COUNT(DISTINCT r.user_token) FROM login_records r WHERE r.dataset_id = datasets.id) AS n_users "
            "FROM datasets ORDER BY id DESC"
        ).fetchall()
    out = db.rows_to_dicts(rows, ("available_attributes",))
    for d in out:
        d["has_labels"] = bool(d["has_labels"])
    return out


def delete_dataset(dataset_id: int) -> bool:
    with db.session() as conn:
        cur = conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        return cur.rowcount > 0


def load_records(dataset_id: int) -> pd.DataFrame:
    """Load a stored dataset as the frame the feature extractor expects (chronological)."""
    df = db.read_frame(
        f"SELECT {', '.join(RECORD_COLUMNS)} FROM login_records WHERE dataset_id = ? ORDER BY ts, row_number",  # nosec B608  # noqa: S608
        (dataset_id,),
    )
    df["ts"] = pd.to_datetime(df["ts"])
    for c in ("login_success", "session_duration", "label"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def page_records(dataset_id: int, limit: int, offset: int) -> Dict[str, Any]:
    with db.session() as conn:
        total = conn.execute("SELECT COUNT(*) FROM login_records WHERE dataset_id = ?", (dataset_id,)).fetchone()[0]
        rows = conn.execute(
            "SELECT id, row_number, user_token, ts, ip_masked, location, device, browser, login_success, "
            "session_duration, label FROM login_records WHERE dataset_id = ? ORDER BY ts, row_number LIMIT ? OFFSET ?",
            (dataset_id, limit, offset),
        ).fetchall()
    return {"total": total, "limit": limit, "offset": offset, "items": db.rows_to_dicts(rows)}


