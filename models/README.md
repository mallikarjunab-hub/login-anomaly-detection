# Delivered models (trained on real login data, 17 December 2026)

Both models were trained on public real-world login data with a chronological 70 / 15 / 15 split. No synthetic data
was used to train or evaluate them.

| Folder | Data | Model version | Test ROC-AUC (IF / AE / **hybrid**) | Role |
|---|---|---|---|---|
| `rba/` | RBA login data set, 3.3M logins, 141 account takeovers | `v20261217-051105-a80b` | 0.981 / 0.975 / **0.983** | the dashboard's active model |
| `lanl/` | LANL authentication data, 4.2M logins, 541 red-team logins | `v20261217-062252-d4fc` | 0.968 / 0.928 / **0.949** | second, independent check |

Each folder holds what training wrote for that version: `report.md` (the evaluation report), the charts
(`comparison.png`, `pr_curves.png`, `score_distributions.png`, `confusion_matrices.png`, `alpha_search.png`,
`ae_loss.png`, `activity_by_hour.png`), `metrics.json`, `config.json` (the exact training configuration),
`metadata.json` (split, features, hyperparameter search, metrics per split) and `training.log`.

Full results, the overfitting check and the limits: [docs/DATASET_RBA.md](../docs/DATASET_RBA.md) (section 6) and
[docs/DATASET_LANL.md](../docs/DATASET_LANL.md).

## Why the model files themselves are not here

A model stores the behavioural baseline of every account it has seen, because "new country for this user" needs the
user's history. For 884,000 real accounts that file is 753 MB (RBA) and GitHub rejects files above 100 MB. The
baselines are also keyed by a pseudonymisation secret that never leaves the installation that trained the model, so
on another installation every user would look new.

## Rebuild them

```bash
# data: see "Reproduce" in docs/DATASET_RBA.md and docs/DATASET_LANL.md (public downloads, about 9 GB)
make train-rba     # upload, train with configs/rba_tuned.json (hyperparameter search on), score the later months
make train-lanl    # the same for LANL with configs/lanl.json
```

Both end with the overfitting / underfitting check (`backend/scripts/fit_check.py`) and the alert-budget table
(`backend/scripts/budget_table.py`). Training is seeded (`random_state` 42).
