"""Background jobs (training, detection) with progress, persisted in SQLite.

Jobs run in a worker thread. Their status, progress stages and result are
written to the ``jobs`` table, so a page reload or a second browser tab sees
the same state, and a server restart cannot leave a job stuck as "running":
on startup any unfinished job is marked ``failed`` (interrupted).
"""
from __future__ import annotations

import json
import logging
import threading
import traceback
import uuid
from typing import Any, Callable, Dict, List, Optional

from app.core import db

log = logging.getLogger(__name__)
_lock = threading.Lock()

ProgressFn = Callable[[str, Optional[str]], None]


class Progress:
    """Collects named stages; each call to ``__call__`` finishes the previous stage and starts a new one."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        self.stages: List[Dict[str, Any]] = []

    def __call__(self, stage: str, detail: Optional[str] = None) -> None:
        now = db.utcnow_iso()
        if self.stages and self.stages[-1]["status"] == "running":
            self.stages[-1]["status"] = "done"
            self.stages[-1]["finished_at"] = now
        self.stages.append({"stage": stage, "detail": detail, "status": "running", "started_at": now, "finished_at": None})
        _update(self.job_id, progress=self.stages)

    def detail(self, detail: str) -> None:
        """Annotate the current stage (e.g. 'epoch 12 / 60')."""
        if self.stages:
            self.stages[-1]["detail"] = detail
            _update(self.job_id, progress=self.stages)

    def finish(self, ok: bool) -> None:
        if self.stages and self.stages[-1]["status"] == "running":
            self.stages[-1]["status"] = "done" if ok else "failed"
            self.stages[-1]["finished_at"] = db.utcnow_iso()


_UPDATABLE = frozenset({"status", "started_at", "finished_at", "progress", "result", "error"})


def _update(job_id: str, **fields: Any) -> None:
    unknown = set(fields) - _UPDATABLE
    if unknown:  # column names are interpolated below, so only known columns may pass
        raise ValueError(f"cannot update job columns {sorted(unknown)}")
    sets, params = [], []
    for k, v in fields.items():
        sets.append(f"{k} = ?")
        params.append(json.dumps(v, default=str) if k in ("progress", "result", "params") else v)
    with _lock, db.session() as conn:
        conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", (*params, job_id))  # nosec B608  # noqa: S608 - whitelisted


def submit(kind: str, fn: Callable[[Progress], Any], params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run ``fn(progress)`` in a background thread and return the job record immediately."""
    job_id = uuid.uuid4().hex[:12]
    with _lock, db.session() as conn:
        conn.execute(
            "INSERT INTO jobs (id, kind, status, created_at, params, progress) VALUES (?, ?, 'queued', ?, ?, '[]')",
            (job_id, kind, db.utcnow_iso(), json.dumps(params or {}, default=str)),
        )

    def runner() -> None:
        progress = Progress(job_id)
        _update(job_id, status="running", started_at=db.utcnow_iso())
        try:
            result = fn(progress)
            progress.finish(True)
            _update(job_id, status="succeeded", result=result, progress=progress.stages, finished_at=db.utcnow_iso())
        except Exception as exc:  # reported to the client via GET /api/jobs/{id}
            log.error("job %s (%s) failed: %s", job_id, kind, traceback.format_exc())
            progress.finish(False)
            _update(job_id, status="failed", error=str(exc) or exc.__class__.__name__,
                    progress=progress.stages, finished_at=db.utcnow_iso())

    threading.Thread(target=runner, name=f"job-{kind}-{job_id}", daemon=True).start()
    return get(job_id)  # type: ignore[return-value]


def get(job_id: str) -> Optional[Dict[str, Any]]:
    with db.session() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return db.row_to_dict(row, ("params", "progress", "result"))


def all_jobs(limit: int = 50, kind: Optional[str] = None) -> List[Dict[str, Any]]:
    sql, params = "SELECT * FROM jobs", []
    if kind:
        sql += " WHERE kind = ?"
        params.append(kind)
    with db.session() as conn:
        rows = conn.execute(sql + " ORDER BY created_at DESC LIMIT ?", (*params, limit)).fetchall()
    return db.rows_to_dicts(rows, ("params", "progress", "result"))


def running(kind: Optional[str] = None) -> List[Dict[str, Any]]:
    return [j for j in all_jobs(200, kind) if j["status"] in ("queued", "running")]


def mark_interrupted() -> int:
    """Called at startup: jobs that were running when the process died can never finish."""
    with _lock, db.session() as conn:
        cur = conn.execute(
            "UPDATE jobs SET status = 'failed', error = 'interrupted by server restart', finished_at = ? "
            "WHERE status IN ('queued', 'running')", (db.utcnow_iso(),),
        )
        return cur.rowcount
