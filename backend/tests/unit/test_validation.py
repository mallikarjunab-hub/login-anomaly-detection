import pandas as pd
import pytest

from app.data.schema import resolve_columns
from app.data.validation import DatasetValidationError, read_csv_bytes, validate_and_clean


def _rows(n=30):
    return pd.DataFrame({
        "user_id": [f"u{i % 5}" for i in range(n)],
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S"),
        "ip_address": ["10.0.0.1"] * n,
        "location": ["India/Hyderabad"] * n,
        "device": ["Laptop"] * n,
        "browser": ["Chrome"] * n,
        "login_status": ["success"] * n,
    })


def test_valid_dataset_is_accepted():
    clean, rep = validate_and_clean(_rows(), min_valid_rows=10)
    assert rep.status == "valid"
    assert rep.rows_valid == 30
    assert set(rep.available_attributes) >= {"ip_address", "location", "device", "browser", "login_status"}
    assert clean["timestamp"].is_monotonic_increasing



def test_file_level_checks():
    assert read_csv_bytes(b"a,b\n1,2\n", "logins.xlsx", 10)[1].status == "invalid"
    assert read_csv_bytes(b"", "x.csv", 10)[1].status == "invalid"
    assert read_csv_bytes(b"user_id,timestamp\n", "x.csv", 10)[1].status == "invalid"
    assert read_csv_bytes(b"\x00\x01\x02binary", "x.csv", 10)[1].status == "invalid"
    df, rep = read_csv_bytes(b"user_id,timestamp\nu1,2026-01-01\n", "x.csv", 10)
    assert rep.status == "valid" and len(df) == 1


def test_invalid_rows_reported_and_dropped():
    df = _rows()
    df.loc[3, "timestamp"] = "not a date"
    df.loc[5, "user_id"] = ""
    df.loc[7, "ip_address"] = "999.1.1.1"
    df.loc[8, "login_status"] = "maybe"
    df = pd.concat([df, df.iloc[[10]]])  # duplicate
    clean, rep = validate_and_clean(df, min_valid_rows=10)
    assert rep.invalid_rows["invalid_timestamp"]["sample_rows"] == [4]
    assert rep.invalid_rows["missing_user_id"]["sample_rows"] == [6]
    assert rep.value_issues["invalid_ip"]["count"] == 1
    assert rep.value_issues["unknown_login_status"]["count"] == 1
    assert rep.duplicates_removed == 1
    assert rep.rows_valid == 28
    assert rep.warnings


def test_optional_attributes_may_be_missing():
    df = _rows()[["user_id", "timestamp"]]
    clean, rep = validate_and_clean(df, min_valid_rows=10)
    assert rep.available_attributes == []
    assert "ip_address" in rep.missing_optional_attributes


def test_too_few_rows_rejected():
    with pytest.raises(DatasetValidationError):
        validate_and_clean(_rows(5), min_valid_rows=10)


def test_aliases_and_location_folding():
    m = resolve_columns(["User ID", "Login Timestamp", "IP Address", "Country", "City", "Browser Name and Version",
                         "OS Name and Version", "Login Successful", "Is Account Takeover"])
    assert m["user_id"] == "User ID"
    assert m["timestamp"] == "Login Timestamp"
    assert m["label"] == "Is Account Takeover"
    assert m["login_status"] == "Login Successful"
    df = pd.DataFrame({
        "User ID": ["a", "b"] * 10, "Login Timestamp": [f"2026-01-01T10:{m:02d}:00Z" for m in range(20)],
        "Country": ["IN", "US"] * 10, "City": ["Hyd", "NYC"] * 10,
        "Login Successful": ["True", "False"] * 10, "Is Account Takeover": ["False"] * 19 + ["True"],
    })
    clean, rep = validate_and_clean(df, min_valid_rows=5)
    assert set(clean["location"]) == {"IN/Hyd", "US/NYC"}
    assert rep.has_labels and rep.label_counts["abnormal"] == 1
    assert set(clean["login_status"]) == {0.0, 1.0}


def test_epoch_timestamps():
    df = _rows()
    df["timestamp"] = [str(1767225600 + i * 60) for i in range(30)]
    clean, _ = validate_and_clean(df, min_valid_rows=10)
    assert clean["timestamp"].iloc[0] == pd.Timestamp("2026-01-01 00:00:00")
