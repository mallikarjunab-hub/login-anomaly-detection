"""Canonical login-record schema and column-name resolution (spec 4.1).

Uploaded CSVs rarely share column names, so each canonical attribute accepts a
list of aliases. Matching ignores case, spaces and punctuation. Only
``user_id`` and ``timestamp`` are required; every other attribute is optional
and the feature extractor adapts to what is present.
"""
from __future__ import annotations

import re
from typing import Dict, List

REQUIRED = ("user_id", "timestamp")

ALIASES: Dict[str, List[str]] = {
    "user_id": ["user_id", "userid", "user", "username", "account", "account_id", "uid", "login_id"],
    "timestamp": ["timestamp", "login_timestamp", "login_time", "datetime", "time", "date_time", "event_time", "logged_at"],
    "ip_address": ["ip_address", "ip", "ipaddress", "source_ip", "client_ip", "src_ip", "remote_ip"],
    "location": ["location", "geo_location", "geographic_location", "geolocation", "geo"],
    "country": ["country", "country_code", "geo_country"],
    "region": ["region", "state", "province"],
    "city": ["city", "geo_city"],
    "device": ["device", "device_type", "device_information", "device_info", "os", "os_name_and_version", "operating_system", "platform"],
    "browser": ["browser", "browser_information", "browser_info", "browser_name_and_version", "user_agent", "user_agent_string"],
    "login_status": ["login_status", "status", "login_successful", "success", "is_success", "result", "outcome", "auth_result"],
    "session_id": ["session_id", "session", "sessionid"],
    "session_duration": ["session_duration", "session_length", "duration", "session_duration_sec", "session_seconds"],
    # Not "round_trip_time_ms": network latency (e.g. the RBA data set's RTT column) is not a session length.
    "label": ["label", "is_anomaly", "anomaly", "is_suspicious", "suspicious", "is_attack", "attack", "is_account_takeover", "ground_truth", "is_malicious", "target"],
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def resolve_columns(columns: List[str]) -> Dict[str, str]:
    """Map canonical attribute -> source column. Exact canonical names win; otherwise the attribute's aliases are
    tried in priority order (their order in ALIASES), so "Browser Name and Version" beats an earlier
    "User Agent String" column and "Device Type" beats "OS Name and Version"."""
    mapping: Dict[str, str] = {}
    # pass 1: exact canonical names
    for col in columns:
        n = _norm(col)
        for canonical in ALIASES:
            if n == _norm(canonical) and canonical not in mapping:
                mapping[canonical] = col
    # pass 2: aliases in each attribute's priority order, not in file column order
    by_norm: Dict[str, str] = {}
    for col in columns:
        by_norm.setdefault(_norm(col), col)
    for canonical, names in ALIASES.items():
        if canonical in mapping:
            continue
        for alias in names:
            match = by_norm.get(_norm(alias))
            if match is not None and match not in mapping.values():
                mapping[canonical] = match
                break
    return mapping


SUCCESS_VALUES = {"success", "successful", "succeeded", "ok", "true", "1", "yes", "y", "pass", "passed", "allowed", "granted"}
FAILURE_VALUES = {"fail", "failed", "failure", "false", "0", "no", "n", "denied", "rejected", "error", "invalid", "blocked"}
POSITIVE_LABELS = {"1", "true", "yes", "y", "anomaly", "anomalous", "suspicious", "attack", "malicious", "abnormal", "-1"}
NEGATIVE_LABELS = {"0", "false", "no", "n", "normal", "benign", "legitimate"}
