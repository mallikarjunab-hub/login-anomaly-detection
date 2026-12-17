"""Human-readable reasons for a detection (FR-08 / NFR 9.5).

Reasons are derived from the unscaled contextual features, so they describe
the behaviour ("first login from this country") rather than model internals.
For flagged events the autoencoder's worst-reconstructed features are added.
They explain an *unusual* event; they do not assert an attack.
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import pandas as pd


def _inv(v: float) -> int:
    return int(round(math.expm1(v)))


def _share(surprise: float) -> str:
    """Inverse of extractor.global_surprise, as a readable share of earlier logins."""
    share = math.exp(-surprise)
    return "less than 0.1%" if share < 0.001 else f"{share:.1%}"


def contextual_reasons(f: pd.DataFrame) -> List[List[str]]:
    out: List[List[str]] = []
    get = lambda row, k: row.get(k, 0.0)  # noqa: E731
    for row in f.to_dict("records"):
        r: List[str] = []
        if row.get("history_status") == "insufficient":
            r.append(f"limited history ({row.get('prior_logins', 0)} prior logins): personal baseline not yet established")
        if get(row, "country_new") > 0:
            r.append("first login from this country for the user")
        elif get(row, "location_new") > 0:
            r.append("first login from this location for the user")
        if get(row, "location_change_speed") >= 0.25:
            hrs = 1.0 / get(row, "location_change_speed") - 1.0
            r.append(f"country changed {hrs:.1f}h after previous login (possible impossible travel)")
        if get(row, "country_global_rarity") >= math.log(100):
            r.append(f"country seen in only {_share(get(row, 'country_global_rarity'))} of earlier logins to the service")
        if get(row, "device_new") > 0:
            r.append("previously unseen device")
        if get(row, "browser_new") > 0:
            r.append("previously unseen browser")
        if get(row, "ip_new") > 0:
            r.append("new IP address for the user")
        if get(row, "ip_shared_users") >= math.log1p(3):
            r.append(f"IP address previously used by {_inv(get(row, 'ip_shared_users'))} other users")
        if get(row, "hour_rarity") >= 0.9:
            r.append("login at an hour the user rarely uses")
        if get(row, "dow_rarity") >= 0.95:
            r.append("login on a day the user rarely uses")
        if get(row, "device_global_rarity") >= math.log(20):
            r.append(f"device type seen in only {_share(get(row, 'device_global_rarity'))} of earlier logins to the service")
        if get(row, "device_users_long_window") >= math.log1p(3):
            r.append(f"this device signed in as {_inv(get(row, 'device_users_long_window'))} other accounts in the "
                     "preceding 24h")
        if get(row, "is_failed") > 0:
            r.append("failed login attempt")
        if get(row, "failed_long_window") >= math.log1p(3):
            r.append(f"{_inv(get(row, 'failed_long_window'))} failed attempts in the preceding 24h")
        if get(row, "consecutive_failed") >= math.log1p(3):
            r.append(f"{_inv(get(row, 'consecutive_failed'))} consecutive failed attempts before this one")
        if get(row, "logins_short_window") >= math.log1p(4):
            r.append(f"{_inv(get(row, 'logins_short_window'))} login attempts in the preceding hour")
        if get(row, "gap_zscore") <= -2.5:
            r.append("much shorter interval since previous login than usual")
        out.append(r)
    return out


def top_reconstruction_features(feature_errors: np.ndarray, names: List[str], k: int = 3) -> List[List[Dict[str, float]]]:
    out = []
    for row in feature_errors:
        idx = np.argsort(-row)[:k]
        out.append([{"feature": names[i].split("__", 1)[-1], "squared_error": round(float(row[i]), 4)} for i in idx])
    return out
