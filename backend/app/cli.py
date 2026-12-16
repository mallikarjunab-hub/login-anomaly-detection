"""Command-line interface for the full workflow without the web server.

    python -m app.cli generate --out data/sample_logins.csv
    python -m app.cli upload data/sample_logins.csv
    python -m app.cli train --dataset 1 [--models hybrid|isolation_forest|autoencoder] [--config cfg.json] [--tune]
    python -m app.cli detect --dataset 2 [--model vXXXX] [--threshold 0.3]
    python -m app.cli models | datasets | runs
    python -m app.cli export-model vXXXX [--out model.zip]
    python -m app.cli import-model model.zip
    python -m app.cli api-key
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import TrainingConfig
from app.core import db


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _unit_interval(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} must be at least 1")
    return value


def _read_password(from_stdin: bool) -> str:
    """Never from a command-line argument (it would land in the shell history and the process list)."""
    if from_stdin:
        return sys.stdin.readline().rstrip("\n")
    import getpass
    first = getpass.getpass("Password (at least 10 characters): ")
    if getpass.getpass("Repeat the password: ") != first:
        raise ValueError("the two passwords do not match")
    return first


def main(argv=None) -> int:
    """Run one command. Expected failures (unknown dataset or model, bad file, invalid config) print one
    ``error: ...`` line to stderr and return 2 instead of a Python traceback."""
    from pydantic import ValidationError

    from app.pipeline.training import TrainingError
    from app.services.runs import Conflict, InvalidRequest, NotFound
    try:
        return _main(argv)
    except (NotFound, Conflict, InvalidRequest, TrainingError, FileNotFoundError, IsADirectoryError, ValueError) as exc:
        # pydantic's ValidationError is a ValueError: show its field errors without the URL footer
        msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()) \
            if isinstance(exc, ValidationError) else (str(exc) or exc.__class__.__name__)
        print(f"error: {msg}", file=sys.stderr)
        return 2


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.cli", description="Login anomaly detection framework")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write a labelled synthetic login CSV")
    g.add_argument("--out", default="data/sample_logins.csv")
    g.add_argument("--users", type=_positive_int, default=150)
    g.add_argument("--days", type=_positive_int, default=90)
    g.add_argument("--anomaly-rate", type=float, default=0.03)
    g.add_argument("--start", default="2026-01-05")
    g.add_argument("--seed", type=int, default=7, help="user population seed")
    g.add_argument("--event-seed", type=int, help="event seed (use a new one + later --start for a future period)")

    u = sub.add_parser("upload", help="validate and store a CSV dataset")
    u.add_argument("csv")
    u.add_argument("--name")

    t = sub.add_parser("train", help="train a model (hybrid, or one detector on its own) on a stored dataset")
    t.add_argument("--dataset", type=int, required=True)
    t.add_argument("--config", help="JSON file with TrainingConfig overrides")
    t.add_argument("--no-activate", action="store_true")
    t.add_argument("--models", choices=["hybrid", "isolation_forest", "autoencoder"],
                   help="what to train (default: from --config, else hybrid)")
    t.add_argument("--tune", action="store_true",
                   help="search IF and AE hyperparameters on the validation split first (slower; needs labels)")

    d = sub.add_parser("detect", help="score a stored dataset with a trained model")
    d.add_argument("--dataset", type=int, required=True)
    d.add_argument("--model")
    d.add_argument("--alpha", type=_unit_interval, help="IF weight in [0, 1] (default: the tuned value)")
    d.add_argument("--threshold", type=_unit_interval, help="hybrid threshold in [0, 1] (default: the tuned value)")
    d.add_argument("--no-history", action="store_true")
    d.add_argument("--export", help="write suspicious logins to this CSV")

    sub.add_parser("datasets")
    sub.add_parser("models")
    sub.add_parser("runs")
    sub.add_parser("api-key", help="print the administrator API key")
    ex = sub.add_parser("export-model", help="write a model version as a zip (model, report, training log, README)")
    ex.add_argument("version")
    ex.add_argument("--out", help="zip path (default: <version>.zip)")
    im = sub.add_parser("import-model", help="install a model zip exported by this application (inactive)")
    im.add_argument("zip")
    sub.add_parser("default-config", help="print the default training configuration")
    ca = sub.add_parser("create-account", help="add a sign-in account (asks for the password, or reads it from stdin)")
    ca.add_argument("--email", required=True)
    ca.add_argument("--name", required=True)
    ca.add_argument("--password-stdin", action="store_true", help="read the password from standard input (scripts)")
    rp = sub.add_parser("reset-password", help="set a new password for an account and end its sessions")
    rp.add_argument("--email", required=True)
    rp.add_argument("--password-stdin", action="store_true")
    sub.add_parser("accounts", help="list sign-in accounts")

    a = p.parse_args(argv)
    db.init_db()

    if a.cmd == "generate":
        from app.data.synthetic import generate_login_dataset
        df = generate_login_dataset(a.users, a.days, a.anomaly_rate, a.start, a.seed, a.event_seed)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out, index=False)
        print(f"wrote {len(df)} rows ({int(df.is_anomaly.sum())} abnormal) to {a.out}")
    elif a.cmd == "upload":
        from app.data.ingestion import ingest_csv
        from app.data.validation import DatasetValidationError
        try:
            ds = ingest_csv(Path(a.csv).read_bytes(), Path(a.csv).name, a.name)
        except DatasetValidationError as exc:
            print("Dataset rejected:", file=sys.stderr)
            _print(exc.report.to_dict())
            return 2
        rep = ds.pop("validation_report")
        _print({"dataset": ds, "warnings": rep["warnings"]})
    elif a.cmd == "train":
        from app.services.runs import train_on_dataset
        cfg = TrainingConfig.model_validate_json(Path(a.config).read_text()) if a.config else TrainingConfig()
        if a.tune:
            cfg.tuning.enabled = True
        if a.models:
            cfg.models = a.models
        out = train_on_dataset(a.dataset, cfg, activate=not a.no_activate)
        s = out["model"]["summary"]
        print(f"model {out['model']['version']}  alpha={s['alpha']:.2f}  threshold={s['threshold']:.4f}  training run #{out['training_run_id']}")
        if s["comparison_test"]:
            print(f"\n{'model':48s} {'prec':>7s} {'recall':>7s} {'f1':>7s} {'fpr':>7s} {'roc_auc':>8s}")
            for r in s["comparison_test"]:
                print(f"{r['model']:48s} {r['precision']:7.4f} {r['recall']:7.4f} {r['f1']:7.4f} {r['false_positive_rate']:7.4f} {r['roc_auc'] or 0:8.4f}")
        print(f"\nreport: {out['report'].get('directory')}/report.md")
    elif a.cmd == "detect":
        from app.services import analytics
        from app.services.runs import detect_on_dataset
        run = detect_on_dataset(a.dataset, a.model, a.alpha, a.threshold, not a.no_history)
        _print({k: run[k] for k in ("id", "model_version", "n_records", "n_suspicious", "suspicious_pct", "n_review", "review_pct",
                           "alpha", "threshold")})
        ev = analytics.evaluation_view(run)
        if ev:
            _print(ev["table"])
        if a.export:
            Path(a.export).write_text(analytics.export_csv(run["id"]))
            print(f"suspicious logins written to {a.export}")
    elif a.cmd == "datasets":
        from app.data.ingestion import list_datasets
        _print(list_datasets())
    elif a.cmd == "models":
        from app.services.runs import list_models
        _print([{k: m[k] for k in ("version", "created_at", "dataset_id", "is_active")} for m in list_models()])
    elif a.cmd == "runs":
        from app.services.runs import list_runs
        _print(list_runs())
    elif a.cmd == "api-key":
        from app.core.security import admin_api_key
        print(admin_api_key())
    elif a.cmd == "export-model":
        from app.services.bundles import export_model
        data, name = export_model(a.version)
        zip_path = Path(a.out or name)
        zip_path.write_bytes(data)
        print(f"wrote {zip_path} ({len(data) / 1e6:.1f} MB)")
    elif a.cmd == "import-model":
        from app.services.bundles import import_model
        res = import_model(Path(a.zip).read_bytes())
        print(f"imported model {res['model']['version']} (inactive; activate it in the dashboard or via the API)")
        for w in res["warnings"]:
            print(f"warning: {w}", file=sys.stderr)
    elif a.cmd == "default-config":
        print(TrainingConfig().model_dump_json(indent=2))
    elif a.cmd in ("create-account", "reset-password"):
        from app.services import accounts
        from app.services.runs import NotFound
        password = _read_password(a.password_stdin)
        if a.cmd == "create-account":
            acc = accounts.create_account(a.email, a.name, password)
            print(f"created account {acc['email']} ({acc['name']}); sign in at the dashboard with this email")
        else:
            match = next((x for x in accounts.list_accounts() if x["email"] == a.email.strip().lower()), None)
            if match is None:
                raise NotFound(f"no account with the email {a.email}")
            accounts.update_account(match["id"], None, password=password)
            print(f"password reset for {match['email']}; their existing sessions have ended")
    elif a.cmd == "accounts":
        from app.services.accounts import list_accounts
        _print(list_accounts())
    return 0


if __name__ == "__main__":
    sys.exit(main())
