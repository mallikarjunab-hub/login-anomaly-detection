"""SQLite persistence (Layer 1: data management).

Plain ``sqlite3`` keeps the dependency footprint small. Each call opens a short
lived connection, which is safe with FastAPI's thread pool.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

from app.config import get_settings

_RESULTS_COLUMNS_DDL = """    run_id          INTEGER NOT NULL REFERENCES detection_runs(id) ON DELETE CASCADE,
    record_id       INTEGER NOT NULL REFERENCES login_records(id) ON DELETE CASCADE,
    split           TEXT,                     -- train | validation | test | NULL
    history_status  TEXT NOT NULL,            -- 'established' | 'insufficient'
    if_raw          REAL,                     -- detector columns are NULL when the model version does not have
    if_score        REAL,                     -- that detector (Isolation-Forest-only / autoencoder-only versions)
    if_pred         INTEGER,
    ae_error        REAL,
    ae_score        REAL,
    ae_pred         INTEGER,
    hybrid_score    REAL NOT NULL,            -- final score: fused, or the single detector's score
    is_suspicious   INTEGER NOT NULL,
    is_review       INTEGER NOT NULL DEFAULT 0, -- 1 = Review level (unusual login hour only)
    hour_surprise   REAL,                     -- per-user login-hour surprise behind the Review level
    reasons         TEXT,                     -- json list of contributing contextual signals
    PRIMARY KEY (run_id, record_id)
"""
_RESULTS_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_results_run_susp ON detection_results(run_id, is_suspicious, hybrid_score)",
    "CREATE INDEX IF NOT EXISTS ix_results_record ON detection_results(record_id)",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    original_filename TEXT,
    uploaded_at     TEXT NOT NULL,
    status          TEXT NOT NULL,            -- 'valid' | 'invalid'
    n_rows_raw      INTEGER NOT NULL,
    n_rows          INTEGER NOT NULL,         -- rows stored after cleaning
    has_labels      INTEGER NOT NULL DEFAULT 0,
    available_attributes TEXT NOT NULL,       -- json list of canonical attributes present
    validation_report TEXT NOT NULL,          -- json
    time_start      TEXT,
    time_end        TEXT
);

CREATE TABLE IF NOT EXISTS login_records (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id      INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    row_number      INTEGER NOT NULL,         -- 1-based line in the source CSV (excluding header)
    user_token      TEXT NOT NULL,
    ts              TEXT NOT NULL,            -- ISO-8601, UTC
    ip_token        TEXT,
    ip_masked       TEXT,
    location        TEXT,
    device          TEXT,
    browser         TEXT,
    login_success   INTEGER,                  -- 1 / 0 / NULL (unknown)
    session_id      TEXT,
    session_duration REAL,
    label           INTEGER                   -- 1 = abnormal, 0 = normal, NULL = unlabelled
);
CREATE INDEX IF NOT EXISTS ix_records_dataset_ts ON login_records(dataset_id, ts);
CREATE INDEX IF NOT EXISTS ix_records_user ON login_records(user_token);

CREATE TABLE IF NOT EXISTS models (
    version         TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    dataset_id      INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
    is_active       INTEGER NOT NULL DEFAULT 0,
    config          TEXT NOT NULL,            -- json TrainingConfig
    summary         TEXT NOT NULL,            -- json: alpha, thresholds, metrics, ...
    artifact_dir    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detection_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL,
    dataset_id      INTEGER REFERENCES datasets(id) ON DELETE CASCADE,
    model_version   TEXT REFERENCES models(version) ON DELETE CASCADE,
    kind            TEXT NOT NULL,            -- 'training' | 'detection'
    alpha           REAL NOT NULL,
    threshold       REAL NOT NULL,
    n_records       INTEGER NOT NULL,
    n_suspicious    INTEGER NOT NULL,
    n_review        INTEGER NOT NULL DEFAULT 0, -- Review level (lower severity, not counted as suspicious)
    metrics         TEXT                      -- json, when labels exist
);

""" + "CREATE TABLE IF NOT EXISTS detection_results (\n" + _RESULTS_COLUMNS_DDL + ");\n" + ";\n".join(_RESULTS_INDEXES) + """;
CREATE INDEX IF NOT EXISTS ix_records_dataset_user ON login_records(dataset_id, user_token, ts);

-- Overview data of a run, computed once: a run's results never change after they are stored, and building the
-- charts reads every result row (28 s for 4.3M logins). Rows of another DASHBOARD_VERSION are rebuilt.
CREATE TABLE IF NOT EXISTS run_dashboards (
    run_id          INTEGER PRIMARY KEY REFERENCES detection_runs(id) ON DELETE CASCADE,
    version         INTEGER NOT NULL,
    created_at      TEXT NOT NULL,
    payload         TEXT NOT NULL             -- json
);

CREATE TABLE IF NOT EXISTS jobs (
    id              TEXT PRIMARY KEY,
    kind            TEXT NOT NULL,            -- 'training' | 'detection'
    status          TEXT NOT NULL,            -- queued | running | succeeded | failed
    created_at      TEXT NOT NULL,
    started_at      TEXT,
    finished_at     TEXT,
    params          TEXT,                     -- json
    progress        TEXT,                     -- json list of stages
    result          TEXT,                     -- json
    error           TEXT
);
CREATE INDEX IF NOT EXISTS ix_jobs_created ON jobs(created_at);

-- People who sign in to the dashboard (every account is an administrator). Passwords are stored only as salted
-- scrypt hashes; token_version is bound into each session token, so a reset or a disable ends existing sessions.
CREATE TABLE IF NOT EXISTS accounts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    email           TEXT NOT NULL UNIQUE COLLATE NOCASE,
    name            TEXT NOT NULL,
    password_hash   TEXT NOT NULL,
    active          INTEGER NOT NULL DEFAULT 1,
    token_version   INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    last_login_at   TEXT
);
"""


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(get_settings().db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")   # safe with WAL, much faster bulk inserts
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


@contextmanager
def session() -> Iterator[sqlite3.Connection]:
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


RESULT_COLUMNS = ("run_id", "record_id", "split", "history_status", "if_raw", "if_score", "if_pred", "ae_error",
                  "ae_score", "ae_pred", "hybrid_score", "is_suspicious", "is_review", "hour_surprise", "reasons")


def _relax_detector_columns(conn: sqlite3.Connection) -> None:
    """Databases created before single-model versions had NOT NULL detector columns. SQLite cannot drop a NOT NULL
    constraint in place, so rebuild the table once (same rows, same indexes) in one transaction."""
    info = {r[1]: r[3] for r in conn.execute("PRAGMA table_info(detection_results)").fetchall()}
    if not info.get("if_raw"):
        return
    cols = ", ".join(RESULT_COLUMNS)
    if conn.in_transaction:
        conn.commit()
    # SQLite's documented table-rebuild procedure: foreign keys off (only settable outside a transaction) so the
    # copy is exact, then one explicit transaction (Python's sqlite3 does not open one for DDL) - all steps or none.
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("ALTER TABLE detection_results RENAME TO detection_results_old")
        conn.execute("DROP INDEX IF EXISTS ix_results_run_susp")
        conn.execute("DROP INDEX IF EXISTS ix_results_record")
        conn.execute("CREATE TABLE detection_results (\n" + _RESULTS_COLUMNS_DDL + ")")
        for index in _RESULTS_INDEXES:
            conn.execute(index)
        conn.execute(f"INSERT INTO detection_results ({cols}) SELECT {cols} FROM detection_results_old")  # nosec B608  # noqa: S608 - fixed column list
        conn.execute("DROP TABLE detection_results_old")
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")


# Columns added after the first release: (table, column, definition). Added in place on start-up.
MIGRATIONS = (
    ("detection_runs", "n_review", "INTEGER NOT NULL DEFAULT 0"),
    ("detection_results", "is_review", "INTEGER NOT NULL DEFAULT 0"),
    ("detection_results", "hour_surprise", "REAL"),
)


def init_db() -> None:
    with session() as conn:
        conn.executescript(SCHEMA)
        for table, column, definition in MIGRATIONS:
            have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if column not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        _relax_detector_columns(conn)


def ping() -> bool:
    try:
        with session() as conn:
            conn.execute("SELECT 1").fetchone()
        return True
    except sqlite3.Error:
        return False


def row_to_dict(row: Optional[sqlite3.Row], json_fields: tuple = ()) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    d = dict(row)
    for f in json_fields:
        if d.get(f) is not None:
            d[f] = json.loads(d[f])
    return d


def rows_to_dicts(rows: List[sqlite3.Row], json_fields: tuple = ()) -> List[Dict[str, Any]]:
    return [d for d in (row_to_dict(r, json_fields) for r in rows) if d is not None]


def read_frame(sql: str, params: tuple = ()) -> pd.DataFrame:
    with session() as conn:
        return pd.read_sql_query(sql, conn, params=params)
