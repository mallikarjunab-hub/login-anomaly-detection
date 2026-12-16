"""E2E: the complete workflow through the command line, as documented in the README."""
import json
from pathlib import Path

import pandas as pd
import pytest

from tests.e2e.conftest import E2E_KEY, run_cli


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    return tmp_path_factory.mktemp("e2e-cli")


def _json(out: str):
    """First JSON value in the output (``detect`` prints the run summary, then the evaluation table)."""
    start = min(i for i in (out.find("{"), out.find("[")) if i >= 0)
    return json.JSONDecoder().raw_decode(out[start:])[0]


def test_full_cli_workflow(workspace, fast_config_file):
    train_csv, later_csv, export = workspace / "train.csv", workspace / "later.csv", workspace / "suspicious.csv"

    r = run_cli(workspace, "generate", "--users", "30", "--days", "30", "--seed", "4", "--out", str(train_csv))
    assert r.returncode == 0, r.stderr
    assert "rows" in r.stdout and train_csv.exists()
    r = run_cli(workspace, "generate", "--users", "30", "--days", "8", "--seed", "4", "--event-seed", "8",
                "--start", "2026-02-10", "--out", str(later_csv))
    assert r.returncode == 0, r.stderr

    up1 = run_cli(workspace, "upload", str(train_csv), "--name", "cli-train")
    up2 = run_cli(workspace, "upload", str(later_csv))
    assert up1.returncode == 0 and up2.returncode == 0, up1.stderr + up2.stderr
    ds1, ds2 = _json(up1.stdout)["dataset"]["id"], _json(up2.stdout)["dataset"]["id"]

    tr = run_cli(workspace, "train", "--dataset", str(ds1), "--config", str(fast_config_file))
    assert tr.returncode == 0, tr.stderr
    assert "alpha=" in tr.stdout and "Hybrid" in tr.stdout and "report.md" in tr.stdout

    det = run_cli(workspace, "detect", "--dataset", str(ds2), "--export", str(export))
    assert det.returncode == 0, det.stderr
    summary = _json(det.stdout)
    assert summary["n_records"] > 0 and {"n_suspicious", "n_review", "alpha", "threshold"} <= set(summary)
    exported = pd.read_csv(export)
    assert len(exported) == summary["n_suspicious"]

    models = _json(run_cli(workspace, "models").stdout)
    assert len(models) == 1 and models[0]["is_active"]
    runs = _json(run_cli(workspace, "runs").stdout)
    assert {r["kind"] for r in runs} == {"training", "detection"}
    assert run_cli(workspace, "api-key").stdout.strip() == E2E_KEY
    assert json.loads(run_cli(workspace, "default-config").stdout)["review"]["target_rate"] == 0.01


def test_cli_tune_flag_searches_and_reports(workspace, fast_config_file):
    cfg = json.loads(fast_config_file.read_text())
    cfg["tuning"] = {"if_n_estimators": [20, 40], "if_max_samples": ["auto"], "if_max_features": [1.0],
                     "ae_architectures": [[8, 3]], "ae_noise_std": [0.0, 0.1], "trial_epochs": 2}
    small = workspace / "tune.json"
    small.write_text(json.dumps(cfg))
    datasets = _json(run_cli(workspace, "datasets").stdout)
    tr = run_cli(workspace, "train", "--dataset", str(datasets[-1]["id"]), "--config", str(small), "--tune", "--no-activate")
    assert tr.returncode == 0, tr.stderr
    report = next(w for w in tr.stdout.split() if w.endswith("report.md"))
    text = Path(report).read_text()
    assert "Hyperparameter search (validation split)" in text and "Chosen: isolation forest" in text


@pytest.mark.parametrize("args, message", [
    (["train", "--dataset", "999"], "dataset 999 not found"),
    (["detect", "--dataset", "999"], "dataset 999 not found"),
    (["upload", "/definitely/missing.csv"], "No such file"),
    (["train", "--dataset", "1", "--config", "/definitely/missing.json"], "No such file"),
    (["detect", "--dataset", "1", "--threshold", "7"], "not between 0 and 1"),
    (["generate", "--days", "0"], "must be at least 1"),
])
def test_cli_errors_are_one_clean_line(workspace, args, message):
    # regression: these used to end in a Python traceback
    r = run_cli(workspace, *args)
    assert r.returncode == 2
    assert message in r.stderr and "Traceback" not in r.stderr


def test_cli_rejects_invalid_csv_with_report(workspace):
    bad = workspace / "bad.csv"
    bad.write_text("name,colour\nx,blue\n")
    r = run_cli(workspace, "upload", str(bad))
    assert r.returncode == 2 and "Dataset rejected" in r.stderr and "Missing required column" in r.stdout


def test_cli_rejects_invalid_config(workspace):
    cfg = workspace / "bad.json"
    cfg.write_text('{"split": {"train": 0.95}}')
    r = run_cli(workspace, "train", "--dataset", "1", "--config", str(cfg))
    assert r.returncode == 2 and "train + validation must be < 1" in r.stderr and "Traceback" not in r.stderr
