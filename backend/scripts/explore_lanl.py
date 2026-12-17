"""Explore the LANL "Comprehensive, Multi-Source Cyber-Security Events" data set and build a login test set from it.

Data: Los Alamos National Laboratory, https://csr.lanl.gov/data/cyber1/ (A. D. Kent, 2015). 58 consecutive days of
real, de-identified authentication events from LANL's corporate network, plus "redteam.txt": 749 authentication
events a red team made with compromised credentials. Unlike RBA, nothing here is synthesised.

Put auth.txt.gz and redteam.txt.gz in data/external/lanl/, then filter the user-account events once (the full file
is 1.05 billion events, most of them made by computer accounts):

    gzip -dc data/external/lanl/auth.txt.gz | LC_ALL=C grep -E '^[0-9]+,U[0-9]+@DOM1,' > data/external/lanl/auth_users.txt
    python scripts/explore_lanl.py profile                  # one pass -> data/external/lanl/lanl_profile.json
    python scripts/explore_lanl.py subset --fraction 0.1    # -> data/external/lanl_train.csv + lanl_future.csv

Field mapping (only what the data really contains, nothing invented):

    user_id       source user, e.g. U66@DOM1
    timestamp     ANCHOR + time (LANL publishes seconds since an unpublished start; see ANCHOR)
    device        source computer, the machine the user authenticates from
    login_status  Success / Fail
    label         1 if the event is in redteam.txt (exact match on time, user, source and destination computer)

LANL has no IP address, geolocation, browser or session length, so those features are simply absent. The
destination computer is not mapped: the project has no field with that meaning.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "external"
SRC = EXT / "lanl"
AUTH = SRC / "auth_users.txt"
REDTEAM = SRC / "redteam.txt.gz"
CHUNK = 5_000_000
COLS = ["time", "src_user", "dst_user", "src_comp", "dst_comp", "auth_type", "logon_type", "orientation", "outcome"]
# LANL does not publish the calendar start of "time". Any fixed anchor gives the same features except weekday,
# which is consistent within the data but not tied to real weekdays. A Monday keeps day 1 a weekday.
ANCHOR = pd.Timestamp("2015-01-05 00:00:00")
DAY = 86_400
# Accounts above this many logons in the 58 days (about 1,700 a day) behave like services, not people: one has 8.2M.
# The cap applies to every user, victims included: it keeps 98 of the 104 victims and 611 of the 749 red-team events.
MAX_LOGONS = 100_000


def _chunks():
    return pd.read_csv(AUTH, header=None, names=COLS, chunksize=CHUNK, dtype={"time": "int64"}, engine="c")


def _redteam() -> pd.DataFrame:
    return pd.read_csv(REDTEAM, header=None, names=["time", "src_user", "src_comp", "dst_comp"], dtype={"time": "int64"})


def _mark(c: pd.DataFrame, rt: pd.DataFrame) -> pd.Series:
    key = ["time", "src_user", "src_comp", "dst_comp"]
    hit = c[key].merge(rt[key].drop_duplicates().assign(_rt=1), on=key, how="left")["_rt"].fillna(0).astype(int)
    hit.index = c.index
    return hit


def profile() -> None:
    rt = _redteam()
    t0, n = time.time(), 0
    orient, outcome, logon_type, auth_type = Counter(), Counter(), Counter(), Counter()
    rt_orient, rt_outcome, rt_logon_type = Counter(), Counter(), Counter()
    logon_users, logon_days = Counter(), Counter()
    matched = set()
    for i, c in enumerate(_chunks()):
        n += len(c)
        orient.update(c["orientation"].value_counts().to_dict())
        outcome.update(c["outcome"].value_counts().to_dict())
        hit = _mark(c, rt) == 1
        if hit.any():
            h = c[hit]
            rt_orient.update(h["orientation"].value_counts().to_dict())
            rt_outcome.update(h["outcome"].value_counts().to_dict())
            rt_logon_type.update(h["logon_type"].value_counts().to_dict())
            matched.update(map(tuple, h[["time", "src_user", "src_comp", "dst_comp"]].itertuples(index=False)))
        lo = c[c["orientation"] == "LogOn"]
        logon_type.update(lo["logon_type"].value_counts().to_dict())
        auth_type.update(lo["auth_type"].value_counts().to_dict())
        logon_users.update(lo["src_user"].value_counts().to_dict())
        logon_days.update((lo["time"] // DAY).value_counts().to_dict())
        print(f"  chunk {i + 1}: {n:,} rows, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    per_user = pd.Series(logon_users)
    rt_users = set(rt["src_user"])
    out = {
        "user_events": n, "orientation": dict(orient.most_common()), "outcome": dict(outcome),
        "logon": {"rows": int(per_user.sum()), "users": len(per_user), "logon_type": dict(logon_type.most_common()),
                  "auth_type": dict(auth_type.most_common(8)),
                  "per_user": {q: float(per_user.quantile(q)) for q in (0.1, 0.5, 0.9, 0.99, 1.0)},
                  "per_day": {int(k): int(v) for k, v in sorted(logon_days.items())}},
        "redteam": {"events": len(rt), "unique_events": int(len(rt.drop_duplicates())), "users": len(rt_users),
                    "matched_in_auth": len(matched), "orientation": dict(rt_orient), "outcome": dict(rt_outcome),
                    "logon_type": dict(rt_logon_type),
                    "first_day": int(rt["time"].min() // DAY), "last_day": int(rt["time"].max() // DAY),
                    "victim_logons_per_user": {q: float(per_user.reindex(list(rt_users)).fillna(0).quantile(q))
                                               for q in (0.0, 0.5, 1.0)}},
        "seconds": round(time.time() - t0),
    }
    per_user.rename("logons").rename_axis("user_id").reset_index().to_csv(SRC / "lanl_user_counts.csv.gz", index=False)
    (SRC / "lanl_profile.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def subset(fraction: float, seed: int = 42, prefix: str = "lanl", split_day: Optional[int] = None) -> None:
    """All red-team victims + a uniform random share of every other user, under one rule (as for RBA): at most
    MAX_LOGONS logons. Victims are therefore over-represented by 1 / fraction; precision has to be corrected for it.

    Kept events: LogOn events of those users (the logins; LogOff / TGS / TGT are bookkeeping of the same sessions).
    <prefix>_train.csv  days before split_day (contains every red-team event): upload, train, evaluate
    <prefix>_future.csv the remaining days, same users, no red-team events: alert volume on unseen later data
    """
    rt = _redteam()
    victims = set(rt["src_user"])
    counts = pd.read_csv(SRC / "lanl_user_counts.csv.gz").set_index("user_id")["logons"]
    eligible = counts[counts <= MAX_LOGONS]
    victims = victims & set(eligible.index)
    others = eligible[~eligible.index.isin(victims)]
    keep = set(others.sample(frac=fraction, random_state=seed).index) | victims
    split_day = split_day if split_day is not None else int(rt["time"].max() // DAY) + 1
    outs = {"train": EXT / f"{prefix}_train.csv", "future": EXT / f"{prefix}_future.csv"}
    for f in outs.values():
        f.unlink(missing_ok=True)
    t0, written, labels = time.time(), Counter(), Counter()
    for i, raw in enumerate(_chunks()):
        c = raw[(raw["orientation"] == "LogOn") & raw["src_user"].isin(keep)]
        if not len(c):
            continue
        out = pd.DataFrame({
            "user_id": c["src_user"].to_numpy(),
            "timestamp": (ANCHOR + pd.to_timedelta(c["time"].to_numpy(), unit="s")).strftime("%Y-%m-%d %H:%M:%S"),
            "device": c["src_comp"].to_numpy(),
            "login_status": c["outcome"].to_numpy(),
            "label": _mark(c, rt).to_numpy(),
        })
        early = (c["time"] // DAY < split_day).to_numpy()
        for name, part in (("train", out[early]), ("future", out[~early])):
            if len(part):
                part.to_csv(outs[name], mode="a", header=not outs[name].exists(), index=False)
                written[name] += len(part)
                labels[name] += int(part["label"].sum())
        print(f"  chunk {i + 1}: kept {sum(written.values()):,} rows, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    summary = {"users_sampled": len(keep) - len(victims), "victims": len(victims), "fraction": fraction, "seed": seed,
               "max_logons": MAX_LOGONS, "split_day": split_day, "anchor": str(ANCHOR), "rows": dict(written), "redteam_rows": dict(labels),
               "files": {k: f"{v.name} ({v.stat().st_size / 1e6:.1f} MB)" for k, v in outs.items()},
               "seconds": round(time.time() - t0)}
    (EXT / f"{prefix}_subset.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["profile", "subset"])
    p.add_argument("--fraction", type=float, default=0.1, help="subset: share of non-victim users (default 0.1)")
    p.add_argument("--prefix", default="lanl", help="subset: output file prefix in data/external (default lanl)")
    p.add_argument("--split-day", type=int, default=None, help="subset: first day of the future file "
                   "(default: the day after the last red-team event)")
    a = p.parse_args()
    if not AUTH.exists():
        print(f"error: {AUTH} not found (see the filter command at the top of this script)", file=sys.stderr)
        return 2
    if a.cmd == "profile":
        profile()
    else:
        subset(a.fraction, prefix=a.prefix, split_day=a.split_day)
    return 0


if __name__ == "__main__":
    sys.exit(main())
