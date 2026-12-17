"""Dashboard data (FR-08, FR-09). Everything is JSON-ready for any frontend.

Identifiers are always pseudonymised tokens and masked IPs (NFR 9.3).
"""
from __future__ import annotations

import io
import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.core import db
from app.pipeline.core import REVIEW_REASON
from app.services.runs import get_run

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

RESULT_SQL = """
SELECT r.record_id, l.row_number, l.user_token, l.ts, l.ip_masked, l.location, l.device, l.browser,
       l.login_success, l.session_duration, l.label,
       r.split, r.history_status, r.if_raw, r.if_score, r.if_pred, r.ae_error, r.ae_score, r.ae_pred,
       r.hybrid_score, r.is_suspicious, r.is_review, r.hour_surprise, r.reasons
FROM detection_results r JOIN login_records l ON l.id = r.record_id
WHERE r.run_id = ?
"""

DISCLAIMER = ("'Suspicious' means the login deviates from learned behaviour. It is not a confirmed "
              "security incident and should be reviewed by an administrator. 'Review' is a lower-severity "
              "level: the login is normal except for an hour the user almost never uses.")
REVIEW_NOTE = "lower severity - flagged for its unusual login hour; confirm with the user if it persists"
CLASSIFICATIONS = ("suspicious", "review", "normal")


def run_frame(run_id: int) -> pd.DataFrame:
    df = db.read_frame(RESULT_SQL, (run_id,))
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def _counts(series: pd.Series, top: int = 10) -> List[Dict[str, Any]]:
    vc = series.fillna("unknown").value_counts().head(top)
    return [{"value": str(k), "count": int(v)} for k, v in vc.items()]


def _by_class(df: pd.DataFrame, key: pd.Series, index: List[Any]) -> List[Dict[str, Any]]:
    tab = pd.crosstab(key, df["is_suspicious"]).reindex(index, fill_value=0)
    out = []
    for k in index:
        normal = int(tab.loc[k].get(0, 0)) if k in tab.index else 0
        susp = int(tab.loc[k].get(1, 0)) if k in tab.index else 0
        out.append({"bucket": k, "normal": normal, "suspicious": susp, "total": normal + susp})
    return out


def _histogram(values: np.ndarray, bins: np.ndarray) -> List[int]:
    h, _ = np.histogram(np.clip(values, bins[0], bins[-1]), bins=bins)
    return [int(x) for x in h]


DASHBOARD_VERSION = 1   # raise when the shape or wording of dashboard() changes, so stored copies are rebuilt


def dashboard(run_id: int) -> Dict[str, Any]:
    """Overview data for one run, built on first use and then read from ``run_dashboards``."""
    get_run(run_id)  # 404 for an unknown run
    with db.session() as conn:
        row = conn.execute("SELECT payload FROM run_dashboards WHERE run_id = ? AND version = ?",
                           (run_id, DASHBOARD_VERSION)).fetchone()
    if row is not None:
        return json.loads(row["payload"])
    data = build_dashboard(run_id)
    with db.session() as conn:
        conn.execute("INSERT OR REPLACE INTO run_dashboards (run_id, version, created_at, payload) VALUES (?, ?, ?, ?)",
                     (run_id, DASHBOARD_VERSION, db.utcnow_iso(), json.dumps(data, default=str)))
    return data


def build_dashboard(run_id: int) -> Dict[str, Any]:
    run = get_run(run_id)
    df = run_frame(run_id)
    n = len(df)
    k = int(df["is_suspicious"].sum())
    rv = int(df["is_review"].sum())

    overview = {
        "run_id": run_id,
        "model_version": run["model_version"],
        "dataset_id": run["dataset_id"],
        "kind": run["kind"],
        "total_records": n,
        "normal": n - k - rv,
        "suspicious": k,
        "suspicious_pct": round(100.0 * k / n, 3) if n else 0.0,
        "review": rv,
        "review_pct": round(100.0 * rv / n, 3) if n else 0.0,
        "users_with_review_activity": int(df.loc[df["is_review"] == 1, "user_token"].nunique()),
        "users": int(df["user_token"].nunique()),
        "users_with_suspicious_activity": int(df.loc[df["is_suspicious"] == 1, "user_token"].nunique()),
        "insufficient_history_records": int((df["history_status"] == "insufficient").sum()),
        "failed_logins": int((df["login_success"] == 0).sum()),
        "time_start": df["ts"].min().isoformat() if n else None,
        "time_end": df["ts"].max().isoformat() if n else None,
        "alpha": run["alpha"],
        "threshold": run["threshold"],
        "disclaimer": DISCLAIMER,
    }

    # ---- login activity analysis
    by_hour = _by_class(df, df["ts"].dt.hour, list(range(24)))
    by_day = _by_class(df, df["ts"].dt.dayofweek.map(lambda d: DAY_NAMES[d]), DAY_NAMES)
    dates = df["ts"].dt.strftime("%Y-%m-%d")
    by_date = _by_class(df, dates, sorted(dates.unique().tolist()))
    per_user = df.groupby("user_token").agg(logins=("record_id", "size"), suspicious=("is_suspicious", "sum"))
    span_days = max((df["ts"].max() - df["ts"].min()).total_seconds() / 86400.0, 1.0) if n else 1.0
    freq_bins = np.array([0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, np.inf])
    freq_hist = np.histogram(per_user["logins"], bins=freq_bins)[0]
    frequency = {
        "logins_per_user_histogram": [
            {"range": f"{int(freq_bins[i]) + 1}-{'+' if np.isinf(freq_bins[i + 1]) else int(freq_bins[i + 1])}", "users": int(c)}
            for i, c in enumerate(freq_hist)
        ],
        "mean_logins_per_user": round(float(per_user["logins"].mean()), 2) if n else 0,
        "median_logins_per_user": float(per_user["logins"].median()) if n else 0,
        "mean_logins_per_user_per_day": round(float(per_user["logins"].mean() / span_days), 3) if n else 0,
        "most_active_users": [
            {"user_token": u, "logins": int(r.logins), "suspicious": int(r.suspicious)}
            for u, r in per_user.sort_values("logins", ascending=False).head(10).iterrows()
        ],
        "users_with_most_suspicious": [
            {"user_token": u, "logins": int(r.logins), "suspicious": int(r.suspicious)}
            for u, r in per_user[per_user["suspicious"] > 0].sort_values("suspicious", ascending=False).head(10).iterrows()
        ],
    }
    status = df["login_success"].map({1.0: "success", 0.0: "failed"}).fillna("unknown")
    distribution = {
        "classification": [{"value": "normal", "count": n - k - rv}, {"value": "suspicious", "count": k},
                           {"value": "review", "count": rv}],
        "login_status": _by_class(df, status, ["success", "failed", "unknown"]),
        "history_status": _by_class(df, df["history_status"], ["established", "insufficient"]),
        "top_locations": _counts(df["location"]),
        "top_devices": _counts(df["device"]),
        "top_browsers": _counts(df["browser"]),
        "suspicious_by_location": _counts(df.loc[df["is_suspicious"] == 1, "location"]),
        "suspicious_by_device": _counts(df.loc[df["is_suspicious"] == 1, "device"]),
    }

    # ---- score distributions
    bins = np.linspace(0, 1, 21)
    scores: Dict[str, Any] = {"bins": [round(float(b), 3) for b in bins]}
    for col in ("if_score", "ae_score", "hybrid_score"):
        if df[col].isna().all():  # the model version has no such detector
            scores[col] = None
            continue
        scores[col] = {
            "normal": _histogram(df.loc[df["is_suspicious"] == 0, col].to_numpy(), bins),
            "suspicious": _histogram(df.loc[df["is_suspicious"] == 1, col].to_numpy(), bins),
        }
    scores["threshold"] = run["threshold"]
    # model agreement: how often IF and AE individually agree with the hybrid decision
    both = df["if_pred"].notna().all() and df["ae_pred"].notna().all()
    scores["agreement"] = {
        "if_and_ae_flag": int(((df["if_pred"] == 1) & (df["ae_pred"] == 1)).sum()),
        "only_if_flags": int(((df["if_pred"] == 1) & (df["ae_pred"] == 0)).sum()),
        "only_ae_flags": int(((df["if_pred"] == 0) & (df["ae_pred"] == 1)).sum()),
        "hybrid_flags": k,
    } if both else None

    top = df[df["is_suspicious"] == 1].sort_values("hybrid_score", ascending=False).head(20)
    return {
        "overview": overview,
        "activity": {"by_hour": by_hour, "by_weekday": by_day, "by_date": by_date, "frequency": frequency},
        "distribution": distribution,
        "scores": scores,
        "top_suspicious": [_record({str(k): v for k, v in r.items()}) for r in top.to_dict("records")],
        "evaluation": evaluation_view(run),
    }


def evaluation_view(run: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    metrics = run.get("metrics")
    if not metrics:
        return None
    split = "test" if metrics.get("test") else ("all" if metrics.get("all") else None)
    if split is None:
        return None
    block = metrics[split]
    names = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder", "hybrid": "Hybrid (IF + AE)"}
    return {
        "split": split,
        "table": [
            {"model": names[key], "key": key, **{m: block[key][m] for m in ("precision", "recall", "f1", "false_positive_rate", "roc_auc", "pr_auc")},
             "confusion_matrix": block[key]["confusion_matrix"]}
            for key in names
            # single-model versions: only the detector they have (its row equals the final classification)
            if key in block and (key != "hybrid" or ("isolation_forest" in block and "autoencoder" in block))
        ],
    }


def _classification(r: Dict[str, Any]) -> str:
    if r["is_suspicious"]:
        return "suspicious"
    return "review" if r.get("is_review") else "normal"


def _record(r: Dict[str, Any]) -> Dict[str, Any]:
    reasons = json.loads(r["reasons"]) if r.get("reasons") else {}
    status = r.get("login_success")
    cls = _classification(r)
    signals = reasons.get("signals", [])
    if cls == "review":
        signals = [REVIEW_REASON, *[s for s in signals if "hour the user rarely uses" not in s]]
    surprise = r.get("hour_surprise")
    return {
        "record_id": int(r["record_id"]),
        "source_row": int(r["row_number"]),
        "user_token": r["user_token"],
        "timestamp": pd.Timestamp(r["ts"]).isoformat(),
        "ip_address": r["ip_masked"],
        "location": r["location"],
        "device": r["device"],
        "browser": r["browser"],
        "login_status": None if status is None or pd.isna(status) else ("success" if status == 1 else "failed"),
        "history_status": r["history_status"],
        "split": r.get("split"),
        # None when the model version was trained without that detector
        "isolation_forest_score": _round(r["if_score"], 5),
        "isolation_forest_raw": _round(r["if_raw"], 5),
        "autoencoder_reconstruction_error": _round(r["ae_error"], 6),
        "autoencoder_score": _round(r["ae_score"], 5),
        "final_anomaly_score": round(float(r["hybrid_score"]), 5),
        "classification": cls,
        "hour_surprise": None if surprise is None or pd.isna(surprise) else round(float(surprise), 3),
        "if_flag": None if _missing(r["if_pred"]) else bool(r["if_pred"]),
        "ae_flag": None if _missing(r["ae_pred"]) else bool(r["ae_pred"]),
        "ground_truth": None if r.get("label") is None or pd.isna(r.get("label")) else ("abnormal" if r["label"] == 1 else "normal"),
        "reasons": signals,
        "ae_top_features": reasons.get("ae_top_features", []),
        "note": ("unusual behaviour - not a confirmed incident" if cls == "suspicious"
                 else REVIEW_NOTE if cls == "review" else None),
    }


def get_result(run_id: int, record_id: int) -> Dict[str, Any]:
    """One scored event plus the context an analyst needs to judge it (FR-08)."""
    run = get_run(run_id)
    with db.session() as conn:
        row = conn.execute(RESULT_SQL + " AND r.record_id = ?", (run_id, record_id)).fetchone()
        if row is None:
            from app.services.runs import NotFound
            raise NotFound(f"record {record_id} not found in run {run_id}")
        rec = _record(dict(row))
        prior = conn.execute(
            "SELECT COUNT(*) FROM detection_results r JOIN login_records l ON l.id = r.record_id "
            "WHERE r.run_id = ? AND l.user_token = ? AND l.ts < ?",
            (run_id, rec["user_token"], dict(row)["ts"]),
        ).fetchone()[0]
    rec["user_logins_before_in_run"] = int(prior)
    rec["run"] = {"id": run_id, "alpha": run["alpha"], "threshold": run["threshold"], "model_version": run["model_version"]}
    return rec


def query_results(
    run_id: int,
    classification: Optional[str] = None,
    user_token: Optional[str] = None,
    split: Optional[str] = None,
    min_score: Optional[float] = None,
    history_status: Optional[str] = None,
    sort: str = "score_desc",
    limit: int = 50,
    offset: int = 0,
    search: Optional[str] = None,
) -> Dict[str, Any]:
    get_run(run_id)
    sql = RESULT_SQL
    params: list = [run_id]
    if search:  # part of a user token or masked IP, as typed in the dashboard search box
        escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like = f"%{escaped}%"
        sql += " AND (l.user_token LIKE ? ESCAPE '\\' OR l.ip_masked LIKE ? ESCAPE '\\')"
        params += [like, like]
    if classification == "suspicious":
        sql += " AND r.is_suspicious = 1"
    elif classification == "review":
        sql += " AND r.is_suspicious = 0 AND r.is_review = 1"
    elif classification == "normal":
        sql += " AND r.is_suspicious = 0 AND r.is_review = 0"
    if user_token:
        sql += " AND l.user_token = ?"
        params.append(user_token)
    if split:
        sql += " AND r.split = ?"
        params.append(split)
    if min_score is not None:
        sql += " AND r.hybrid_score >= ?"
        params.append(min_score)
    if history_status:
        sql += " AND r.history_status = ?"
        params.append(history_status)
    order = {"score_desc": "r.hybrid_score DESC", "score_asc": "r.hybrid_score ASC", "time_desc": "l.ts DESC", "time_asc": "l.ts ASC"}
    with db.session() as conn:
        # Only constant SQL fragments are interpolated: every value is a "?" parameter and ORDER BY is whitelisted.
        total = conn.execute(f"SELECT COUNT(*) FROM ({sql})", params).fetchone()[0]  # nosec B608  # noqa: S608
        rows = conn.execute(f"{sql} ORDER BY {order.get(sort, order['score_desc'])} LIMIT ? OFFSET ?", [*params, limit, offset]).fetchall()
    return {"total": total, "limit": limit, "offset": offset, "items": [_record(dict(r)) for r in rows]}


def export_csv(run_id: int, only_suspicious: bool = True, classification: Optional[str] = None) -> str:
    """``classification`` (suspicious / review / normal) wins over ``only_suspicious``."""
    cls = classification if classification in CLASSIFICATIONS else ("suspicious" if only_suspicious else None)
    res = query_results(run_id, classification=cls, limit=10_000_000)
    df = pd.DataFrame(res["items"])
    if not df.empty:
        df["reasons"] = df["reasons"].map("; ".join)
        df = df.drop(columns=["ae_top_features"])
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def _round(v: Any, digits: int) -> Optional[float]:
    return None if _missing(v) else round(float(v), digits)
