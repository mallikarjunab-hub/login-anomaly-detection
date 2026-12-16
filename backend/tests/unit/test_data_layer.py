"""Column resolution, CSV reading, timestamp parsing, synthetic data and ingestion helpers."""
import numpy as np
import pandas as pd
import pytest

from app.data.ingestion import _if_text, _session_token, pseudonymize_frame
from app.data.schema import resolve_columns
from app.data.synthetic import generate_login_dataset
from app.data.validation import DatasetValidationError, parse_timestamps, read_csv_bytes, validate_and_clean


class TestResolveColumns:
    def test_aliases_case_and_punctuation(self):
        m = resolve_columns(["User Name", "Login-Time", "Source IP", "Is_Attack"])
        assert m == {"user_id": "User Name", "timestamp": "Login-Time", "ip_address": "Source IP", "label": "Is_Attack"}

    def test_exact_canonical_name_beats_alias(self):
        # "user" is an alias of user_id, but an exact "user_id" column must win
        assert resolve_columns(["user", "user_id", "timestamp"])["user_id"] == "user_id"

    def test_one_column_maps_to_one_attribute(self):
        m = resolve_columns(["status", "timestamp", "uid"])
        assert list(m.values()).count("status") == 1

    def test_real_rba_header_uses_alias_priority(self):
        # regression (found on the public RBA data set): columns were matched in file order, so the free-form
        # "User Agent String" became the browser and "OS Name and Version" the device; RTT became session length
        cols = ["index", "Login Timestamp", "User ID", "Round-Trip Time [ms]", "IP Address", "Country", "Region", "City",
                "ASN", "User Agent String", "Browser Name and Version", "OS Name and Version", "Device Type",
                "Login Successful", "Is Attack IP", "Is Account Takeover"]
        m = resolve_columns(cols)
        assert m["browser"] == "Browser Name and Version"
        assert m["device"] == "Device Type"
        assert m["label"] == "Is Account Takeover"
        assert "session_duration" not in m

    def test_alias_fallback_when_preferred_column_is_absent(self):
        assert resolve_columns(["uid", "time", "User Agent String"])["browser"] == "User Agent String"

    def test_unknown_columns_ignored(self):
        assert resolve_columns(["foo", "bar"]) == {}


class TestReadCsvBytes:
    @pytest.mark.parametrize("content, name, msg", [
        (b"a,b\n1,2\n", "x.xlsx", "Unsupported file type"),
        (b"", "x.csv", "empty"),
        (b"\x00\x01binary", "x.csv", "binary"),
        (b"onlyone\n1\n", "x.csv", "at least two columns"),
        (b"a,b\n", "x.csv", "no data rows"),
    ])
    def test_rejections(self, content, name, msg):
        df, rep = read_csv_bytes(content, name, max_mb=1)
        assert df is None and msg in " ".join(rep.errors)

    def test_size_limit(self):
        df, rep = read_csv_bytes(b"a,b\n" + b"1,2\n" * 300_000, "x.csv", max_mb=1)
        assert df is None and "limit" in rep.errors[0]

    def test_bom_and_latin1(self):
        df, _ = read_csv_bytes("﻿user,time\nzoë,2026-01-01\n".encode(), "x.csv", 1)
        assert list(df.columns) == ["user", "time"] and df.iloc[0, 0] == "zoë"
        df, _ = read_csv_bytes("user,time\nzo\xeb,2026-01-01\n".encode("latin-1"), "x.csv", 1)
        assert df.iloc[0, 0] == "zoë"


class TestParseTimestamps:
    def test_mixed_formats_to_naive_utc(self):
        out = parse_timestamps(pd.Series(["2026-01-02T10:00:00Z", "2026-01-02 12:00:00+02:00", "1767348000",
                                          "1767348000000", "garbage", ""]))
        assert out.iloc[0] == pd.Timestamp("2026-01-02 10:00:00")
        assert out.iloc[1] == pd.Timestamp("2026-01-02 10:00:00")     # offset converted to UTC
        assert out.iloc[2] == pd.Timestamp("2026-01-02 10:00:00")     # epoch seconds
        assert out.iloc[3] == pd.Timestamp("2026-01-02 10:00:00")     # epoch milliseconds
        assert pd.isna(out.iloc[4]) and pd.isna(out.iloc[5])
        assert out.dt.tz is None


class TestValidateAndClean:
    def test_missing_required_column(self):
        with pytest.raises(DatasetValidationError) as exc:
            validate_and_clean(pd.DataFrame({"user": ["a"], "ip": ["1.1.1.1"]}), min_valid_rows=1)
        assert "timestamp" in exc.value.report.errors[0]

    def test_country_city_fold_into_location(self):
        raw = pd.DataFrame({"user": ["a"] * 3, "time": ["2026-01-01 10:00"] * 3,
                            "country": ["IN", "IN", ""], "city": ["Pune", "", ""]})
        clean, rep = validate_and_clean(raw, min_valid_rows=1)
        assert clean["location"].tolist()[:2] == ["IN/Pune", "IN/?"]
        assert pd.isna(clean["location"].iloc[2])
        assert rep.column_mapping["location"] == "country+city"


class TestThinHistoryWarning:
    @staticmethod
    def _frame(logins_per_user, n_users, abnormal_first=False):
        rows = []
        for u in range(n_users):
            for i in range(logins_per_user):
                rows.append({"user": f"u{u}", "time": f"2026-01-{1 + i % 28:02d} {u % 24:02d}:{i % 60:02d}",
                             "label": int(abnormal_first and i == 0 and u < 3)})
        return pd.DataFrame(rows)

    def test_warns_when_most_logins_have_little_history(self):
        _, rep = validate_and_clean(self._frame(2, 60, abnormal_first=True), min_valid_rows=1)
        msg = [w for w in rep.warnings if "earlier logins" in w]
        assert msg and msg[0].startswith("100% of logins") and "100% of the labelled abnormal" in msg[0]
        assert "configs/rba.json" in msg[0]

    def test_no_warning_for_long_histories(self):
        _, rep = validate_and_clean(self._frame(40, 10), min_valid_rows=1)
        assert not any("earlier logins" in w for w in rep.warnings)


class TestSynthetic:
    @pytest.mark.parametrize("days", [1, 3, 6, 7])
    def test_short_periods_work(self, days):
        # regression: days < 7 crashed with "low >= high" / "high <= 0" in rng.integers
        df = generate_login_dataset(n_users=30, days=days, seed=5)
        assert len(df) > 0
        span = (pd.to_datetime(df["login_timestamp"]).max() - pd.to_datetime(df["login_timestamp"]).min()).days
        assert span <= days + 1

    @pytest.mark.parametrize("kw", [{"days": 0}, {"n_users": 0}, {"days": -3}])
    def test_rejects_empty_periods(self, kw):
        with pytest.raises(ValueError):
            generate_login_dataset(**{"n_users": 5, "days": 10, **kw})

    def test_deterministic_and_labelled(self):
        a = generate_login_dataset(n_users=10, days=10, seed=1)
        b = generate_login_dataset(n_users=10, days=10, seed=1)
        pd.testing.assert_frame_equal(a, b)
        assert set(a["is_anomaly"].astype(int).unique()) <= {0, 1}

    def test_event_seed_changes_events_not_users(self):
        a = generate_login_dataset(n_users=10, days=10, seed=1, event_seed=1)
        b = generate_login_dataset(n_users=10, days=10, seed=1, event_seed=2)
        assert set(a["user_id"]) & set(b["user_id"])
        assert not a["login_timestamp"].equals(b["login_timestamp"])


class TestIngestionHelpers:
    def test_if_text(self):
        f = _if_text(str.upper)
        assert f("ab") == "AB" and f(None) is None and f(np.nan) is None and f(pd.NA) is None

    def test_session_token(self):
        assert _session_token("abc").startswith("s_")
        assert _session_token("   ") is None  # regression guard: used to call .replace on None

    def test_pseudonymize_frame_has_no_raw_identifiers(self):
        raw = generate_login_dataset(n_users=5, days=8, seed=2).astype(str).replace({"nan": ""})
        clean, _ = validate_and_clean(raw, min_valid_rows=1)
        rec = pseudonymize_frame(clean)
        assert not set(raw["user_id"]) & set(rec["user_token"])
        assert not set(raw["ip_address"]) & set(rec["ip_token"].dropna())
        assert rec["ip_masked"].dropna().str.endswith((".x", "/48")).all()
