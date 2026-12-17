"""Attacks caught at several alert budgets, for a stored training run (read from the project's database).

    python scripts/budget_table.py --run <training run id> [--split test]

For each model the logins of the split are ranked by score; a budget of 1% means "alert on the top 1%". The table
shows how many labelled attacks fall inside each budget, and the precision. It needs no threshold, so it shows what
the ranking is worth at every operating point, not only at the configured one.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402

BUDGETS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05)


def table(run: int, split: str) -> dict:
    con = sqlite3.connect(str(get_settings().db_path))
    d = pd.read_sql("SELECT r.if_score, r.ae_score, r.hybrid_score, r.is_suspicious, l.label FROM detection_results r "
                    "JOIN login_records l ON l.id = r.record_id WHERE r.run_id = ? AND r.split = ?", con, params=(run, split))
    y = (d["label"] == 1).to_numpy()
    out: dict = {"run": run, "split": split, "logins": len(d), "attacks": int(y.sum()),
                 "base_rate": f"1 in {round(len(d) / max(int(y.sum()), 1)):,}", "budgets": {}}
    for name, col in (("isolation_forest", "if_score"), ("autoencoder", "ae_score"), ("hybrid", "hybrid_score")):
        if d[col].isna().all():
            continue
        order = np.argsort(-d[col].to_numpy(), kind="stable")
        rows = []
        for b in BUDGETS:
            k = int(round(len(d) * b))
            tp = int(y[order[:k]].sum())
            rows.append({"budget_pct": round(100 * b, 2), "alerts": k, "caught": tp,
                         "recall": round(tp / max(int(y.sum()), 1), 3), "precision": round(tp / max(k, 1), 5),
                         "lift": round((tp / max(k, 1)) / (y.mean() or 1), 1)})
        out["budgets"][name] = rows
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    t = table(a.run, a.split)
    if a.json:
        print(json.dumps(t, indent=2))
        return 0
    print(f"run #{t['run']} · {t['split']} split · {t['logins']:,} logins · {t['attacks']} attacks ({t['base_rate']})")
    for name, rows in t["budgets"].items():
        print(f"\n{name}\n{'budget':>8s} {'alerts':>9s} {'caught':>7s} {'recall':>7s} {'precision':>10s} {'lift':>7s}")
        for r in rows:
            print(f"{r['budget_pct']:>7}% {r['alerts']:>9,} {r['caught']:>7} {r['recall']:>7.3f} {r['precision']:>10.5f} {r['lift']:>6}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
