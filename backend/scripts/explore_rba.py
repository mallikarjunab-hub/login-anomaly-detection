"""Explore the public RBA login data set (Wiefling et al., 2022) and build a test subset for this project.

Data: "Login Data Set for Risk-Based Authentication", CC-BY 4.0. The same file is on Kaggle (dasgroup/rba-dataset)
and on Zenodo (https://zenodo.org/records/6782156, no account needed). Put rba-dataset.csv (9 GB, ~31M rows)
in data/external/.

    python scripts/explore_rba.py profile     # one streaming pass -> data/external/rba_profile.json + user counts
    python scripts/explore_rba.py subset      # second pass -> data/external/rba_train.csv + rba_future.csv (test sets)
    python scripts/explore_rba.py subset --fraction 0.25 --prefix rba_large   # fair, large sample (see subset())
    python scripts/explore_rba.py attack-ip --db DATA_DIR/login_anomaly.db --run 1 --csv data/external/rba_train.csv
                                              # score a stored run against the second label, "Is Attack IP"

The file is far larger than memory, so both passes stream it in chunks and read only the columns they need.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "external"
CSV = EXT / "rba-dataset.csv"
CHUNK = 1_000_000

TS, USER, RTT, IP, COUNTRY, REGION, CITY, ASN = ("Login Timestamp", "User ID", "Round-Trip Time [ms]", "IP Address",
                                                 "Country", "Region", "City", "ASN")
BROWSER, OS, DEVICE, OK, ATTACK, ATO = ("Browser Name and Version", "OS Name and Version", "Device Type",
                                        "Login Successful", "Is Attack IP", "Is Account Takeover")
BOOL = {"True": True, "False": False, "true": True, "false": False}


def _chunks(cols):
    return pd.read_csv(CSV, usecols=cols, chunksize=CHUNK, dtype={USER: "int64", COUNTRY: "string", REGION: "string",
                       CITY: "string", DEVICE: "string", IP: "string", BROWSER: "string", OS: "string"},
                       true_values=["True", "true"], false_values=["False", "false"])


def profile() -> None:
    cols = [TS, USER, RTT, IP, COUNTRY, REGION, CITY, ASN, BROWSER, OS, DEVICE, OK, ATTACK, ATO]
    t0 = time.time()
    n = 0
    users = pd.Series(dtype="int64")
    months, hours, countries, devices, oses = Counter(), Counter(), Counter(), Counter(), Counter()
    missing = Counter()
    lab = Counter()
    fake_ip = fake_asn = 0
    rtt = []
    ato_rows = []
    attack_users = set()
    ts_min, ts_max = None, None
    for i, c in enumerate(_chunks(cols)):
        n += len(c)
        ts = pd.to_datetime(c[TS], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
        missing["timestamp_unparseable"] += int(ts.isna().sum())
        ts_min = ts.min() if ts_min is None else min(ts_min, ts.min())
        ts_max = ts.max() if ts_max is None else max(ts_max, ts.max())
        months.update(ts.dt.strftime("%Y-%m").value_counts().to_dict())
        hours.update(ts.dt.hour.value_counts().to_dict())
        users = users.add(c[USER].value_counts(), fill_value=0)
        for col in (RTT, COUNTRY, ASN, BROWSER, OS, DEVICE):
            missing[col] += int(c[col].isna().sum())
        for col in (REGION, CITY):
            missing[col] += int((c[col].isna() | (c[col] == "-")).sum())
        countries.update(c[COUNTRY].value_counts().to_dict())
        devices.update(c[DEVICE].fillna("<empty>").value_counts().to_dict())
        oses.update(c[OS].str.split(" ").str[0].value_counts().to_dict())
        fake_ip += int(c[IP].str.startswith("10.").sum())
        fake_asn += int((c[ASN] >= 500_000).sum())
        rtt.append(c[RTT].dropna().sample(min(20_000, int(c[RTT].notna().sum())), random_state=i).to_numpy())
        okb, att, ato = c[OK].astype(bool), c[ATTACK].astype(bool), c[ATO].astype(bool)
        lab["success"] += int(okb.sum())
        lab["attack_ip"] += int(att.sum())
        lab["attack_ip_success"] += int((att & okb).sum())
        lab["ato"] += int(ato.sum())
        lab["ato_success"] += int((ato & okb).sum())
        lab["ato_and_attack_ip"] += int((ato & att).sum())
        attack_users.update(c.loc[att, USER].unique().tolist())
        if ato.any():
            ato_rows.append(c.loc[ato, [TS, USER, COUNTRY, REGION, CITY, ASN, DEVICE, BROWSER, OS, OK, ATTACK]])
        print(f"  chunk {i + 1}: {n:,} rows, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)

    users = users.astype("int64")
    users.rename_axis("user_id").rename("logins").to_csv(EXT / "rba_user_counts.csv.gz")
    ato = pd.concat(ato_rows) if ato_rows else pd.DataFrame()
    ato.to_csv(EXT / "rba_ato_rows.csv", index=False)
    ato_users = ato[USER].unique() if len(ato) else []
    depth = users.to_numpy()
    rtt_all = np.concatenate(rtt) if rtt else np.array([])
    q = lambda a, ps: {f"p{p}": float(np.percentile(a, p)) for p in ps} if len(a) else {}  # noqa: E731

    out = {
        "rows": n, "seconds": round(time.time() - t0, 1),
        "time_range": [str(ts_min), str(ts_max)],
        "rows_per_month": dict(sorted(months.items())),
        "rows_per_hour_utc": {int(k): v for k, v in sorted(hours.items())},
        "users": int(len(users)),
        "logins_per_user": {"mean": float(depth.mean()), **q(depth, [50, 75, 90, 95, 99, 99.9]), "max": int(depth.max())},
        "users_by_history": {f">={k}": int((depth >= k).sum()) for k in (1, 2, 5, 10, 20, 50, 100, 500)},
        "rows_from_users_with_history": {f">={k}": int(depth[depth >= k].sum()) for k in (5, 10, 20, 50)},
        "labels": dict(lab),
        "users_with_attack_ip_rows": len(attack_users),
        "ato_users": int(len(ato_users)),
        "ato_user_history": {str(u): int(users.get(u, 0)) for u in ato_users},
        "missing": dict(missing),
        "synthetic_placeholders": {"ip_10_0_0_0_8": fake_ip, "asn_ge_500000": fake_asn},
        "rtt_ms": q(rtt_all, [1, 25, 50, 75, 99]),
        "top_countries": dict(countries.most_common(15)),
        "countries": len(countries),
        "device_types": dict(devices.most_common()),
        "os_families": dict(oses.most_common(10)),
    }
    (EXT / "rba_profile.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: out[k] for k in ("rows", "users", "time_range", "labels", "ato_users", "logins_per_user",
                                          "users_by_history", "seconds")}, indent=2, default=str))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["profile", "subset", "attack-ip"])
    p.add_argument("--db", type=Path, help="attack-ip: the project's SQLite database")
    p.add_argument("--run", type=int, help="attack-ip: detection or training run id")
    p.add_argument("--csv", type=Path, help="attack-ip: the CSV that run's dataset was uploaded from")
    p.add_argument("--split", default="test", help="attack-ip: split to score for a training run (default test)")
    p.add_argument("--fraction", type=float, default=None,
                   help="subset: share of all eligible users to sample uniformly (default: 6,000 users)")
    p.add_argument("--prefix", default="rba", help="subset: output file prefix in data/external (default rba)")
    a = p.parse_args()
    if a.cmd == "attack-ip":
        if not (a.db and a.run and a.csv):
            p.error("attack-ip needs --db, --run and --csv")
        print(json.dumps(attack_ip(a.db, a.run, a.csv, a.split), indent=2))
        return 0
    if not CSV.exists():
        print(f"error: {CSV} not found (download rba-dataset.zip from Zenodo or Kaggle and unzip it there)", file=sys.stderr)
        return 2
    if a.cmd == "profile":
        profile()
    else:
        subset(fraction=a.fraction, prefix=a.prefix)
    return 0


SPLIT_AT = pd.Timestamp("2020-12-01")   # every account takeover in the data happens before this date
MAX_LOGINS = 1000   # excludes service / shared / bot accounts (one account alone has 45% of all rows); no victim has more


def subset(n_users: int = 6000, fraction: Optional[float] = None, seed: int = 42, prefix: str = "rba") -> None:
    """All takeover victims + a uniform random sample of the other accounts with at most MAX_LOGINS logins.

    Normal accounts are drawn by the same rule the victims pass (any activity level up to MAX_LOGINS). An earlier
    version required >= 10 logins of normal accounts only; 59% of victims have fewer, so "new user" then meant
    "victim" and inflated every score (docs/DATASET_RBA.md, section 5).

    <prefix>_train.csv   Feb - Nov 2020 (contains all 141 takeovers): upload, train, evaluate (chronological split)
    <prefix>_future.csv  Dec 2020 - Feb 2021, same users, no takeovers: run detection on unseen later data
    """
    counts = pd.read_csv(EXT / "rba_user_counts.csv.gz").set_index("user_id")["logins"]
    ato_users = set(pd.read_csv(EXT / "rba_ato_rows.csv")[USER].unique().tolist())
    eligible = counts[(counts <= MAX_LOGINS) & ~counts.index.isin(ato_users)]
    drawn = eligible.sample(frac=fraction, random_state=seed) if fraction else eligible.sample(n_users, random_state=seed)
    sample = set(drawn.index.tolist())
    keep = sample | ato_users
    outs = {"train": EXT / f"{prefix}_train.csv", "future": EXT / f"{prefix}_future.csv"}
    for f in outs.values():
        f.unlink(missing_ok=True)
    t0, written = time.time(), Counter()
    for i, raw in enumerate(pd.read_csv(CSV, chunksize=CHUNK, dtype=str, keep_default_na=False)):
        c = raw[raw[USER].astype("int64").isin(keep)].drop(columns=["index"])
        ts = pd.to_datetime(c[TS], format="%Y-%m-%d %H:%M:%S.%f")
        for name, part in (("train", c[ts < SPLIT_AT]), ("future", c[ts >= SPLIT_AT])):
            if len(part):
                part.to_csv(outs[name], mode="a", header=not outs[name].exists(), index=False)
                written[name] += len(part)
        print(f"  chunk {i + 1}: kept {sum(written.values()):,} rows, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    summary = {"users_sampled": len(sample), "fraction": fraction, "ato_users": len(ato_users), "seed": seed,
               "max_logins": MAX_LOGINS, "split_at": str(SPLIT_AT.date()),
               "rows": dict(written), "files": {k: f"{v.name} ({v.stat().st_size / 1e6:.1f} MB)" for k, v in outs.items()}}
    for name, f in outs.items():
        d = pd.read_csv(f, usecols=[USER, ATO, ATTACK, OK, DEVICE, COUNTRY], dtype=str)  # booleans stay "True"/"False"
        per_user = d.groupby(USER).size()
        summary[name] = {"rows": len(d), "users": int(d[USER].nunique()), "ato": int((d[ATO] == "True").sum()),
                         "attack_ip": int((d[ATTACK] == "True").sum()), "success_rate": round(float((d[OK] == "True").mean()), 3),
                         "logins_per_user_median": float(per_user.median()),
                         "device_types": d[DEVICE].value_counts().head(6).to_dict(),
                         "top_countries": d[COUNTRY].value_counts().head(5).to_dict()}
    (EXT / f"{prefix}_subset.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def attack_ip(db: Path, run: int, csv: Path, split: str = "test") -> dict:
    """Score a stored run against "Is Attack IP" (IPs the service saw in credential-stuffing attacks).

    The project stores only the label it was trained on (Is Account Takeover), so the second label is joined back from
    the source CSV by row number. Training runs are scored on one split; detection runs on every row.
    """
    import sqlite3

    from sklearn.metrics import roc_auc_score

    con = sqlite3.connect(str(db))
    q = ("SELECT l.row_number, r.split, r.if_score, r.ae_score, r.hybrid_score, r.is_suspicious, l.login_success "
         "FROM detection_results r JOIN login_records l ON l.id = r.record_id WHERE r.run_id = ?")
    d = pd.read_sql(q, con, params=(run,))
    if d["split"].notna().any():
        d = d[d["split"] == split]
    src = pd.read_csv(csv, usecols=[ATTACK, ATO], dtype=str)
    src.index = np.arange(1, len(src) + 1)  # row_number is 1-based, header excluded
    d["attack_ip"] = (src.loc[d["row_number"], ATTACK].to_numpy() == "True").astype(int)
    d["ato"] = (src.loc[d["row_number"], ATO].to_numpy() == "True").astype(int)
    y = d["attack_ip"]
    out: dict = {"rows": len(d), "attack_ip_rows": int(y.sum()), "attack_ip_share": round(float(y.mean()), 4),
                 "attack_ip_failed_share": round(float((d.loc[y == 1, "login_success"] == 0).mean()), 3) if y.any() else None}
    if 0 < y.sum() < len(y):
        out["roc_auc"] = {k: round(float(roc_auc_score(y, d[c])), 3)
                          for k, c in (("isolation_forest", "if_score"), ("autoencoder", "ae_score"), ("hybrid", "hybrid_score"))}
        alerts = d["is_suspicious"] == 1
        out["alerts"] = {"n": int(alerts.sum()), "attack_ip_recall": round(float(alerts[y == 1].mean()), 4),
                         "share_of_alerts_from_attack_ips": round(float(y[alerts].mean()), 3) if alerts.any() else None}
        out["roc_auc_without_takeover_rows"] = round(float(roc_auc_score(y[d["ato"] == 0], d.loc[d["ato"] == 0, "hybrid_score"])), 3)
    return out


if __name__ == "__main__":
    sys.exit(main())
