"""Dataset validation and cleaning (FR-01, FR-02).

``validate_and_clean`` turns an arbitrary login CSV into the canonical frame
used everywhere else, and produces a human-readable validation report:

* file-level problems (not CSV, empty, unparseable, required columns missing)
  are *errors*: the dataset is rejected;
* row-level problems (missing user, bad timestamp, ...) drop the row and are
  reported with sample row numbers;
* value-level problems in optional fields (bad IP, unknown status) keep the
  row, blank the value and are reported as warnings.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.config import FeatureConfig
from app.core.security import is_valid_ip
from app.data.schema import (
    FAILURE_VALUES,
    NEGATIVE_LABELS,
    POSITIVE_LABELS,
    REQUIRED,
    SUCCESS_VALUES,
    resolve_columns,
)

CANONICAL_COLUMNS = [
    "row_number", "user_id", "timestamp", "ip_address", "location", "device", "browser",
    "login_status", "session_id", "session_duration", "label",
]
SAMPLE_ROWS = 10


@dataclass
class ValidationReport:
    status: str = "valid"
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    column_mapping: Dict[str, str] = field(default_factory=dict)
    available_attributes: List[str] = field(default_factory=list)
    missing_optional_attributes: List[str] = field(default_factory=list)
    unused_columns: List[str] = field(default_factory=list)
    rows_raw: int = 0
    rows_valid: int = 0
    duplicates_removed: int = 0
    invalid_rows: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    value_issues: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    missing_values: Dict[str, int] = field(default_factory=dict)
    has_labels: bool = False
    label_counts: Dict[str, int] = field(default_factory=dict)
    time_start: Optional[str] = None
    time_end: Optional[str] = None
    n_users: int = 0

    def error(self, msg: str) -> None:
        self.errors.append(msg)
        self.status = "invalid"

    def add_invalid(self, reason: str, row_numbers: pd.Series, message: str) -> None:
        if len(row_numbers) == 0:
            return
        self.invalid_rows[reason] = {
            "count": int(len(row_numbers)),
            "message": message,
            "sample_rows": [int(r) for r in row_numbers.iloc[:SAMPLE_ROWS]],
        }

    def add_issue(self, reason: str, row_numbers: pd.Series, message: str) -> None:
        if len(row_numbers) == 0:
            return
        self.value_issues[reason] = {
            "count": int(len(row_numbers)),
            "message": message,
            "sample_rows": [int(r) for r in row_numbers.iloc[:SAMPLE_ROWS]],
        }
        self.warnings.append(f"{len(row_numbers)} row(s): {message}")

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class DatasetValidationError(Exception):
    def __init__(self, report: ValidationReport):
        super().__init__("; ".join(report.errors) or "dataset is invalid")
        self.report = report


# --------------------------------------------------------------------------- file level

def read_csv_bytes(content: bytes, filename: Optional[str], max_mb: int) -> Tuple[Optional[pd.DataFrame], ValidationReport]:
    report = ValidationReport()
    if filename and not filename.lower().endswith(".csv"):
        report.error(f"Unsupported file type '{filename}'. Please upload a .csv file.")
        return None, report
    if len(content) == 0:
        report.error("The uploaded file is empty.")
        return None, report
    if len(content) > max_mb * 1024 * 1024:
        report.error(f"File is larger than the {max_mb} MB limit.")
        return None, report
    if b"\x00" in content[:4096]:
        report.error("The file looks binary, not a text CSV.")
        return None, report
    text = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = content.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=True, skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        report.error(f"Could not parse the file as CSV: {exc}")
        return None, report
    if df.shape[1] < 2:
        report.error("The CSV must contain at least two columns (user ID and login timestamp).")
        return None, report
    if df.empty:
        report.error("The CSV has a header but no data rows.")
        return None, report
    return df, report


# --------------------------------------------------------------------------- parsing helpers

def parse_timestamps(values: pd.Series) -> pd.Series:
    """Parse ISO strings, common date formats or unix epochs (s / ms) into naive UTC datetimes."""
    s = values.astype("string").str.strip()
    numeric = pd.to_numeric(s, errors="coerce")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    is_num = numeric.notna()
    if is_num.any():
        num = numeric[is_num]
        unit_ms = num.abs() > 1e11
        parsed_s = pd.to_datetime(num[~unit_ms], unit="s", errors="coerce")
        parsed_ms = pd.to_datetime(num[unit_ms], unit="ms", errors="coerce")
        out.loc[parsed_s.index] = parsed_s
        out.loc[parsed_ms.index] = parsed_ms
    if (~is_num).any():
        parsed = pd.to_datetime(s[~is_num], errors="coerce", utc=True, format="mixed")
        out.loc[parsed.index] = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return out


def _map_tokens(values: pd.Series, positive: set, negative: set) -> pd.Series:
    s = values.astype("string").str.strip().str.lower()
    # "1.0" / "0.0" from spreadsheets
    s = s.str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True)
    out = pd.Series(np.nan, index=values.index, dtype="float64")
    out[s.isin(positive)] = 1.0
    out[s.isin(negative)] = 0.0
    return out


def _clean_text(values: pd.Series) -> pd.Series:
    s = values.astype("string").str.strip()
    s = s.mask(s.isin(["", "nan", "NaN", "null", "NULL", "None", "-", "?"]))
    return s


# --------------------------------------------------------------------------- main entry point

THIN_HISTORY = FeatureConfig.model_fields["min_history"].default  # the default personal-baseline threshold
THIN_HISTORY_WARN = 0.20  # share of logins made with fewer earlier logins than that


def _warn_thin_history(df: pd.DataFrame, report: ValidationReport) -> None:
    """Warn when personal baselines will be thin for much of the data (found on the public RBA data set, where
    default settings scored worse than random; docs/DATASET_RBA.md)."""
    if df.empty:
        return
    prior = df.groupby("user_id", sort=False).cumcount()
    thin = prior < THIN_HISTORY
    share = float(thin.mean())
    if share < THIN_HISTORY_WARN:
        return
    msg = (f"{share:.0%} of logins come from users with fewer than {THIN_HISTORY} earlier logins in this file, "
           f"so personal baselines will be thin")
    abnormal = df["label"] == 1 if "label" in df else pd.Series(False, index=df.index)
    if abnormal.any():
        msg += f" (including {float(thin[abnormal].mean()):.0%} of the labelled abnormal logins)"
    msg += (". Consider training with min_history 1 and population features, as in configs/rba.json "
            "(see docs/DATASET_RBA.md).")
    report.warnings.append(msg)


def validate_and_clean(raw: pd.DataFrame, min_valid_rows: int = 50, report: Optional[ValidationReport] = None) -> Tuple[pd.DataFrame, ValidationReport]:
    report = report or ValidationReport()
    raw = raw.reset_index(drop=True)
    report.rows_raw = int(len(raw))
    mapping = resolve_columns(list(raw.columns))
    report.column_mapping = mapping

    missing_required = [c for c in REQUIRED if c not in mapping]
    if missing_required:
        report.error(
            "Missing required column(s): " + ", ".join(missing_required)
            + f". Found columns: {', '.join(map(str, raw.columns))}."
        )
        raise DatasetValidationError(report)

    df = pd.DataFrame(index=raw.index)
    df["row_number"] = np.arange(1, len(raw) + 1)
    for canonical, col in mapping.items():
        df[canonical] = raw[col]

    # Fold country / region / city into a single location when no explicit location exists.
    if "location" not in mapping:
        parts = [c for c in ("country", "region", "city") if c in mapping]
        if parts:
            loc = _clean_text(df[parts[0]]).fillna("?")
            for p in parts[1:]:
                loc = loc + "/" + _clean_text(df[p]).fillna("?")
            df["location"] = loc.mask(loc.str.replace("/", "").str.replace("?", "") == "")
            mapping["location"] = "+".join(mapping[p] for p in parts)
    df = df.drop(columns=[c for c in ("country", "region", "city") if c in df.columns])

    used = set(mapping.values())
    used |= {p for v in mapping.values() for p in v.split("+")}
    report.unused_columns = [str(c) for c in raw.columns if c not in used]

    for col in CANONICAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    attrs = [c for c in ("ip_address", "location", "device", "browser", "login_status", "session_id", "session_duration", "label") if c in mapping]
    report.available_attributes = attrs
    report.missing_optional_attributes = [
        c for c in ("ip_address", "location", "device", "browser", "login_status", "session_id", "session_duration") if c not in mapping
    ]
    if report.missing_optional_attributes:
        report.warnings.append(
            "Optional attribute(s) not found and will be skipped by feature extraction: "
            + ", ".join(report.missing_optional_attributes)
        )

    # --- text columns
    for col in ("user_id", "ip_address", "location", "device", "browser", "session_id", "login_status", "session_duration", "label"):
        df[col] = _clean_text(df[col])

    # --- required: user id
    bad = df["user_id"].isna()
    report.add_invalid("missing_user_id", df.loc[bad, "row_number"], "user ID is empty")
    df = df[~bad]

    # --- required: timestamp
    ts = parse_timestamps(df["timestamp"])
    bad = ts.isna()
    report.add_invalid("invalid_timestamp", df.loc[bad, "row_number"], "login timestamp is missing or could not be parsed")
    df = df[~bad].copy()
    df["timestamp"] = ts[~bad]
    future = df["timestamp"] > pd.Timestamp.utcnow().tz_localize(None) + pd.Timedelta(days=1)
    report.add_invalid("future_timestamp", df.loc[future, "row_number"], "login timestamp is in the future")
    too_old = df["timestamp"] < pd.Timestamp("1990-01-01")
    report.add_invalid("implausible_timestamp", df.loc[too_old, "row_number"], "login timestamp is before 1990")
    df = df[~(future | too_old)]

    # --- optional: IP
    if "ip_address" in mapping:
        present = df["ip_address"].notna()
        valid = df["ip_address"].where(present).map(lambda v: is_valid_ip(v) if isinstance(v, str) else True)
        bad = present & ~valid.astype(bool)
        report.add_issue("invalid_ip", df.loc[bad, "row_number"], "IP address is not a valid IPv4/IPv6 address (kept, masked as 'invalid')")

    # --- optional: login status
    if "login_status" in mapping:
        raw_status = df["login_status"]
        status = _map_tokens(raw_status, SUCCESS_VALUES, FAILURE_VALUES)
        bad = raw_status.notna() & status.isna()
        report.add_issue("unknown_login_status", df.loc[bad, "row_number"], "login status not recognised as success/failure (treated as unknown)")
        df["login_status"] = status
    else:
        df["login_status"] = np.nan

    # --- optional: session duration
    if "session_duration" in mapping:
        dur = pd.to_numeric(df["session_duration"], errors="coerce")
        bad = df["session_duration"].notna() & (dur.isna() | (dur < 0))
        report.add_issue("invalid_session_duration", df.loc[bad, "row_number"], "session duration is not a non-negative number (treated as missing)")
        df["session_duration"] = dur.where(dur >= 0)
    else:
        df["session_duration"] = np.nan

    # --- optional: ground-truth label
    if "label" in mapping:
        lab = _map_tokens(df["label"], POSITIVE_LABELS, NEGATIVE_LABELS)
        bad = df["label"].notna() & lab.isna()
        report.add_issue("unknown_label", df.loc[bad, "row_number"], "label not recognised (expected 0/1, true/false, normal/anomaly)")
        df["label"] = lab
        report.has_labels = bool(lab.notna().any())
        report.label_counts = {
            "normal": int((lab == 0).sum()),
            "abnormal": int((lab == 1).sum()),
            "unlabelled": int(lab.isna().sum()),
        }
        if report.has_labels and (lab == 1).sum() == 0:
            report.warnings.append("Labels found but no abnormal examples: supervised metrics will be limited.")
    else:
        df["label"] = np.nan

    # --- duplicates (identical event on every canonical attribute)
    key_cols = ["user_id", "timestamp", "ip_address", "location", "device", "browser", "login_status", "session_id"]
    dup = df.duplicated(subset=key_cols, keep="first")
    report.duplicates_removed = int(dup.sum())
    if report.duplicates_removed:
        report.warnings.append(f"{report.duplicates_removed} duplicate login record(s) removed.")
    df = df[~dup]

    # --- missing-value summary (after cleaning)
    report.missing_values = {
        c: int(df[c].isna().sum()) for c in ("ip_address", "location", "device", "browser", "login_status", "session_duration") if c in mapping
    }

    df = df.sort_values(["timestamp", "row_number"], kind="mergesort").reset_index(drop=True)
    df = df[CANONICAL_COLUMNS]
    report.rows_valid = int(len(df))
    report.n_users = int(df["user_id"].nunique())
    _warn_thin_history(df, report)
    if len(df):
        report.time_start = df["timestamp"].min().isoformat()
        report.time_end = df["timestamp"].max().isoformat()

    if report.rows_valid < min_valid_rows:
        report.error(
            f"Only {report.rows_valid} valid row(s) remain after validation; at least {min_valid_rows} are required."
        )
        raise DatasetValidationError(report)
    return df, report
