import math

import numpy as np
import pandas as pd

from app.config import FeatureConfig
from app.features.extractor import ContextFeatureExtractor
from tests.conftest import to_records

ATTRS = ["ip_address", "location", "device", "browser", "login_status", "session_duration"]


def _events(rows):
    df = pd.DataFrame(rows, columns=["user_token", "ts", "ip_token", "location", "device", "browser", "login_success"])
    df["ts"] = pd.to_datetime(df["ts"], format="mixed")
    df["session_duration"] = 100.0
    return df


def _habit(n=10):
    return [("u1", f"2026-01-{d + 1:02d} 09:00", "ip_a", "IN/Hyd", "Laptop", "Chrome", 1) for d in range(n)]


def test_features_are_causal(small_dataset):
    """Appending future records must not change features of earlier records (no leakage)."""
    rec, attrs = to_records(small_dataset)
    cut = len(rec) // 2
    full = ContextFeatureExtractor(FeatureConfig(), attrs).transform(rec)
    prefix = ContextFeatureExtractor(FeatureConfig(), attrs).transform(rec.iloc[:cut])
    num = [c for c in prefix.columns if not c.startswith("cat_") and c != "history_status"]
    np.testing.assert_allclose(full.iloc[:cut][num].to_numpy(float), prefix[num].to_numpy(float))


def test_novelty_and_habit_features():
    rows = _habit() + [("u1", "2026-01-11 03:00", "ip_x", "RU/Moscow", "Server", "curl", 1)]
    f = ContextFeatureExtractor(FeatureConfig(min_history=5), ATTRS).transform(_events(rows))
    last = f.iloc[-1]
    assert last["history_status"] == "established"
    for col in ("ip_new", "location_new", "country_new", "device_new", "browser_new", "ip_change", "device_change"):
        assert last[col] == 1.0, col
    assert last["hour_rarity"] == 1.0
    usual = f.iloc[-2]
    assert usual["ip_new"] == 0 and usual["device_new"] == 0 and usual["hour_rarity"] == 0


def test_new_users_are_neutralised():
    rows = [("new", "2026-01-01 03:00", "ip_z", "RU/Moscow", "Server", "curl", 1),
            ("new", "2026-01-01 04:00", "ip_y", "BR/Rio", "Phone", "Safari", 1)]
    f = ContextFeatureExtractor(FeatureConfig(min_history=5), ATTRS).transform(_events(rows))
    assert (f["history_status"] == "insufficient").all()
    for col in ("ip_new", "location_new", "device_new", "hour_rarity", "location_change_speed"):
        assert (f[col] == 0).all(), col


def test_failed_login_burst_and_frequency():
    rows = _habit(6) + [("u1", f"2026-01-07 09:00:{s:02d}", "ip_a", "IN/Hyd", "Laptop", "Chrome", 0) for s in range(0, 50, 10)]
    f = ContextFeatureExtractor(FeatureConfig(), ATTRS).transform(_events(rows))
    last = f.iloc[-1]
    assert round(math.expm1(last["failed_long_window"])) == 4
    assert round(math.expm1(last["consecutive_failed"])) == 4
    assert round(math.expm1(last["logins_short_window"])) == 4
    assert last["is_failed"] == 1


def test_impossible_travel_speed():
    rows = _habit(6) + [("u1", "2026-01-06 09:30", "ip_b", "US/NYC", "Laptop", "Chrome", 1)]
    f = ContextFeatureExtractor(FeatureConfig(), ATTRS).transform(_events(rows))
    assert f.iloc[-1]["location_change_speed"] > 0.5


def test_state_continues_across_datasets():
    ext = ContextFeatureExtractor(FeatureConfig(min_history=3), ATTRS)
    ext.transform(_events(_habit(5)))
    f = ext.transform(_events([("u1", "2026-02-01 09:00", "ip_a", "IN/Hyd", "Laptop", "Chrome", 1)]))
    assert f.iloc[0]["history_status"] == "established" and f.iloc[0]["ip_new"] == 0
    prof = ext.user_profile("u1")
    assert prof["total_logins"] == 6 and 9 in prof["typical_hours"] and prof["known_devices"] == {"Laptop": 6}


def test_missing_attributes_drop_features():
    ext = ContextFeatureExtractor(FeatureConfig(), [])
    assert "ip_new" not in ext.feature_names and "hour_sin" in ext.feature_names
    df = _events(_habit(3))[["user_token", "ts"]]
    f = ext.transform(df)
    assert len(f) == 3
