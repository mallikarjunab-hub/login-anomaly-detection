#!/bin/sh
# Train and evaluate on a real data set, end to end: upload -> train (70/15/15, chronological) -> score later logins
# -> overfitting check -> alert-budget table.   usage: train_real.sh rba|lanl   (run from the backend directory)
# The CSVs come from scripts/explore_rba.py / scripts/explore_lanl.py (see docs/DATASET_RBA.md, docs/DATASET_LANL.md).
set -e
PY=${PY:-../.venv/bin/python}
export LAD_MAX_UPLOAD_MB=${LAD_MAX_UPLOAD_MB:-4000} TF_CPP_MIN_LOG_LEVEL=3
case "$1" in
  rba)  TRAIN=../data/external/rba_large_train.csv; LATER=../data/external/rba_large_future.csv; CFG=../configs/rba_tuned.json; NAME="RBA real logins" ;;
  lanl) TRAIN=../data/external/lanl_train.csv;      LATER=../data/external/lanl_future.csv;      CFG=../configs/lanl.json;      NAME="LANL real logins" ;;
  *) echo "usage: $0 rba|lanl" >&2; exit 2 ;;
esac
for f in "$TRAIN" "$LATER"; do [ -f "$f" ] || { echo "error: $f not found (build it first, see docs/DATASET_*.md)" >&2; exit 2; }; done
json_field() { "$PY" -I -c 'import json,sys; t=sys.stdin.read(); d=json.loads(t[t.index("{"):]); print(eval(sys.argv[1], {"d": d}))' "$1"; }
D1=$("$PY" -m app.cli upload "$TRAIN" --name "$NAME (train/test)" | json_field 'd["dataset"]["id"]')
D2=$("$PY" -m app.cli upload "$LATER" --name "$NAME (later period, unseen)" | json_field 'd["dataset"]["id"]')
OUT=$("$PY" -m app.cli train --dataset "$D1" --config "$CFG" $TRAIN_FLAGS)
echo "$OUT"
MODEL=$(echo "$OUT" | sed -n 's/^model \(v[0-9a-f-]*\) .*training run #\([0-9]*\)$/\1/p')
RUN=$(echo "$OUT" | sed -n 's/^model \(v[0-9a-f-]*\) .*training run #\([0-9]*\)$/\2/p')
"$PY" -m app.cli detect --dataset "$D2" --model "$MODEL"
"$PY" scripts/fit_check.py "$MODEL"
"$PY" scripts/budget_table.py --run "$RUN"
