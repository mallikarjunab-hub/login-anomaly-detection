# Login Anomaly Detection: Hybrid Isolation Forest + Autoencoder

A machine-learning framework that detects abnormal user login behaviour through context-aware analysis of access patterns.
It implements the requirements document *"A Machine Learning Framework for Detecting Abnormal User Login Behavior Through
Context-Aware Access Pattern Analysis"* (`docs/requirements/`) with a Python / FastAPI backend and a React / Next.js
dashboard built from the Figma designs (*LAD Console*: Overview, Detections, User baselines, Datasets, Models & evaluation,
Reports, Sign in, Accounts).

---

## 1. Quick start

Requirements: Python 3.12 (3.10+ works; the pinned security fixes need it) and Node.js 20.9+. If `python3.12` is
not on your PATH, pass another interpreter: `make install PYTHON=/path/to/python3.12` (e.g. one from `uv python install 3.12`).

```bash
make install        # .venv with backend/requirements.txt + frontend npm packages
make seed-demo      # optional: load data/samples, train a model, score the later month
make create-admin EMAIL=you@example.com NAME="Your Name"   # first sign-in account (asks for a password, 10+ characters)
make serve          # builds the dashboard and serves API + dashboard on http://127.0.0.1:8000 (sign in with that email)
make api-key        # the administrator API key, for scripts and the CLI (people use email + password)
```

Development (two terminals, hot reload):

```bash
make dev-backend    # FastAPI on :8000 (interactive API docs at /docs)
make dev-frontend   # Next.js on :3000, proxies /api to :8000
```

`make help` lists every task. Without `make`, the same commands are plain `uvicorn` / `npm` calls (see `Makefile`).

### Full workflow from the command line (no server needed)

```bash
cd backend
P=../.venv/bin/python
$P -m app.cli generate --out ../data/train_logins.csv                       # labelled synthetic dataset
$P -m app.cli generate --out ../data/future_logins.csv --start 2026-04-05 \
                       --days 30 --event-seed 99                            # same users, a later month
$P -m app.cli upload ../data/train_logins.csv                               # -> dataset 1
$P -m app.cli upload ../data/future_logins.csv                              # -> dataset 2
$P -m app.cli train  --dataset 1                                            # trains, evaluates, writes report
$P -m app.cli train  --dataset 1 --models isolation_forest --no-activate    # one detector on its own
$P -m app.cli export-model <version> --out model.zip                        # hand-over zip (model, report, log)
$P -m app.cli import-model model.zip                                        # install a zip (inactive)
$P -m app.cli detect --dataset 2 --export ../data/suspicious.csv            # scores new data
$P -m app.cli api-key                                                       # prints the admin key (scripts)
$P -m app.cli create-account --email you@example.com --name "Your Name"     # sign-in account (asks for the password)
$P -m app.cli reset-password --email you@example.com                         # new password; ends that person's sessions
$P -m app.cli accounts                                                      # list sign-in accounts
```

### Tests and experiments

```bash
make test           # all backend tests (incl. acceptance tests AC-01..AC-12) + frontend type check and component tests
make test-all       # the full QA pipeline below, in order (~2.5 min)
make experiments    # multi-seed ablations -> docs/EXPERIMENTS.md (~15 min)
```

The QA pipeline runs in six stages; each one can be run on its own:

| # | Stage | Command | Tools | What it covers |
|---|---|---|---|---|
| 1 | Static analysis | `make lint` | ruff, mypy, bandit · ESLint (Next.js + React Hooks rules), tsc | style and bug patterns, types, security patterns (SQL built from strings, secrets) |
| 2 | Unit | `make test-unit` | pytest (`-m unit`) | pseudonymisation and IP masking, metrics, normalisers, thresholds, fusion, validation, synthetic data, config, Review level, explanations |
| 3 | Integration | `make test-integration` | pytest + FastAPI TestClient (`-m integration`) | every route requires the key; datasets, training, models, detection, filters, paging, exports, reports, background jobs, deletes, DB migration |
| 4 | End to end | `make test-e2e` | pytest + subprocesses (`-m e2e`) | the full CLI workflow, and a real uvicorn process over HTTP: upload → background training → background detection → triage → reports, then a server restart |
| 5 | Component | `make test-components` | Vitest + Testing Library (jsdom) | UI components (badges, cards, chips, fields, modal, donut), formatting, the data hooks, sign-in and the auth store |
| 6 | Browser | `make test-playwright` | Playwright in the installed Google Chrome | a new administrator's journey on an empty server through the production build; fails on any console error or failed API call |

### Real-world test data

Besides the synthetic generator, the pipeline is tested on the public **RBA login data set** (31M real-derived
login attempts with incident-response account-takeover labels; Zenodo / Kaggle, CC BY 4.0), on a fair sample of
3.3M logins from 884k accounts. With project defaults the models rank takeovers no better than chance (ROC-AUC 0.50,
because most accounts have almost no history). With `configs/rba.json` the test ROC-AUC is 0.84 and a 2% alert budget
catches 13 of 22 test takeovers, at 0.09% precision (27× the base rate). There the hybrid equals the Isolation Forest
(α = 1). Details, reproduction steps and limits: [docs/DATASET_RBA.md](docs/DATASET_RBA.md).

`make audit` checks dependencies for known CVEs (pip-audit, npm audit) and fails if it finds any.

---

## 2. Architecture (spec section 7)

```
backend/                      Python package, tests and scripts
├── requirements.txt          pinned versions
└── app/
├── config.py                 settings (env) + TrainingConfig (all ML hyper-parameters)
├── main.py                   FastAPI app, error handling, static frontend mount
├── cli.py                    command-line workflow
├── core/                     Layer 1: data management
│   ├── db.py                 SQLite schema + helpers
│   └── security.py           HMAC pseudonymisation, IP masking, admin API key, JWT access tokens
├── data/                     Layer 1: upload & validation
│   ├── schema.py             canonical attributes + column aliases
│   ├── validation.py         FR-01/02 file, row and value validation and cleaning
│   ├── ingestion.py          storage of pseudonymised records
│   └── synthetic.py          labelled synthetic login generator (6 attack scenarios)
├── features/                 Layer 2: data processing
│   ├── extractor.py          FR-03/04 causal contextual features + per-user baselines
│   └── preprocessing.py      FR-02 imputation, scaling, one-hot (fitted on train only)
├── ml/                       Layer 3: machine learning
│   ├── isolation_forest.py   FR-05
│   ├── autoencoder.py        FR-06 (TensorFlow / Keras)
│   ├── fusion.py             FR-07 normalisation, alpha / threshold selection
│   └── artifacts.py          versioned model bundle (save / load)
├── pipeline/                 Layer 3/4
│   ├── training.py           split, fit, calibrate, evaluate (section 6)
│   ├── core.py               shared scoring + classification
│   └── explain.py            human-readable reasons per detection
├── evaluation/               Layer 4
│   ├── metrics.py            precision, recall, F1, FPR, ROC-AUC, PR-AUC
│   └── report.py             markdown report + matplotlib charts
├── services/                 orchestration for API / CLI
│   ├── runs.py               train / detect with persistence, model registry
│   ├── analytics.py          FR-08/09 dashboard aggregations, filters, CSV export
│   └── jobs.py               background training jobs
└── api/                      Layer 5 (API side of the presentation layer)
    ├── deps.py               admin authentication + failed-key throttling
    └── routes.py             REST endpoints
backend/scripts/run_experiments.py   validation experiments -> docs/EXPERIMENTS.md
backend/tests/                       pytest suite
frontend/                     Layer 5: React 19 / Next.js 16 dashboard (static export)
├── src/app/                  one folder per screen: / (overview), detections, users, datasets, models, reports
├── src/components/ui/        design-system components (Badge, Button, Card, StatCard, Chip, Field, Modal, Toast…)
├── src/components/charts/    dependency-free SVG charts (stacked bars, donut, area, grouped bars, α curve)
├── src/components/layout/    app shell: sign-in gate, sidebar, top bar
├── src/components/features/  dialogs shared by screens (run detection, generate data, confirm)
└── src/lib/                  typed API client, hooks, formatting
data/samples/                 sample CSVs (train month + later month)
docs/                         requirements PDF, EXPERIMENTS.md
```

The design tokens in `frontend/src/app/globals.css` mirror the Figma variables and text styles one-to-one, and each
UI component mirrors one Figma component. `npm run build` writes a static export to `frontend/out`, which FastAPI
serves at `/`, so production needs no Node.js server.

Runtime data (gitignored): `data/login_anomaly.db` (SQLite), `data/secrets/` (keys, mode 0600),
`artifacts/models/<version>/` (model bundles), `artifacts/reports/<version>/` (evaluation reports).

---

## 3. End-to-end workflow (spec section 10)

| # | Step | Where |
|---|------|-------|
| 1-2 | Upload and validate CSV | `POST /api/datasets` → `data/validation.py` |
| 3 | Preprocessing (clean, dedupe, parse timestamps, encode, normalise) | `data/validation.py`, `features/preprocessing.py` |
| 4-5 | Contextual features and user behavioural baselines | `features/extractor.py` |
| 6 | Isolation Forest scores | `ml/isolation_forest.py` |
| 7 | Autoencoder reconstruction errors | `ml/autoencoder.py` |
| 8-9 | Normalisation and hybrid fusion | `ml/fusion.py` |
| 10-11 | Threshold → normal / suspicious | `pipeline/core.py` |
| 12 | Dashboard data | `GET /api/detections/{id}/dashboard` |
| 13-14 | Metrics and model comparison | `pipeline/training.py`, `evaluation/` |

---

## 4. Input format (spec 4.1)

CSV with a header row. **Required:** a user identifier and a login timestamp. **Optional:** IP address,
location (or `country` / `region` / `city`, which are combined), device, browser, login status, session ID,
session duration, and a ground-truth label. Column names are matched loosely (case and punctuation ignored, with many
aliases such as `Login Timestamp`, `username`, `Login Successful`, `Is Account Takeover`). Unknown extra columns are
ignored and reported.

| Attribute | Accepted values |
|---|---|
| timestamp | ISO-8601, most date formats, or unix epoch (s / ms); stored as UTC |
| login_status | success/failed, true/false, 1/0, ok/denied, ... |
| label | 1/0, true/false, anomaly/normal, attack/benign, ... (enables evaluation) |

Validation outcome:

* **Rejected (HTTP 422):** not a `.csv`, empty, binary, unparseable, required columns missing, too large, or fewer than
  `LAD_MIN_VALID_ROWS` valid rows. The response lists every error.
* **Rows dropped and reported** (with sample row numbers): missing user ID, unparseable, future or pre-1990 timestamps,
  and exact duplicates.
* **Values blanked with a warning:** invalid IPs, unrecognised status or label values, negative durations.

---

## 5. Contextual features (FR-03) and baselines (FR-04)

Events are processed **in time order per user**. Each feature uses only events *before* the current one, so no future
data leaks into earlier events (a unit test checks this). Features are computed only for attributes the dataset has.

| Group | Features |
|---|---|
| Time | `hour_sin/cos`, `dow_sin/cos`, `is_weekend` |
| Habit deviation | `hour_rarity` (share of the user's past logins outside ±2h), `dow_rarity` |
| Frequency | `logins_short_window` (1h), `logins_long_window` (24h), `log_hours_since_last`, `gap_zscore` (vs the user's usual interval) |
| Failures | `is_failed`, `failed_long_window` (24h), `consecutive_failed`, `user_fail_rate` |
| IP | `ip_change`, `ip_new`, `ip_rarity`, `ip_shared_users` (other accounts seen on this IP) |
| Location | `location_change`, `location_new`, `country_new`, `location_change_speed` (impossible-travel signal) |
| Device / browser | `device_change`, `device_new`, `device_rarity`, `browser_change`, `browser_new`, plus one-hot device/browser |
| Session | `log_session_duration`, `session_duration_zscore` (vs the user's usual session length) |
| Extended (v2) | `hour_circular_deviation` (distance from the user's mean hour, wraps midnight), `ip_subnet_new` (first login from this /24 network), `ip_logins_short_window` / `ip_users_long_window` (activity of the IP across **all** accounts: credential stuffing) |

**Per-user baselines** (typical hours, common days, login rate, known devices, browsers, locations and IPs, failure
rate) are kept in the extractor state, saved with the model, and exposed at `GET /api/models/{v}/users/{token}`.
Detection on a new dataset continues from these baselines.

**New users:** while a user has fewer than `min_history` (default 5) prior logins, baseline-dependent features are set
to neutral values and results carry `history_status = "insufficient"`. New users are therefore not flagged just for
being new, but failed-login bursts and frequency spikes still count. The evaluation reports this group separately.

---

## 6. Models

### Isolation Forest (FR-05)
`sklearn.ensemble.IsolationForest`: 300 trees, `max_samples="auto"`, configurable `contamination` (default `"auto"`).
Raw score = `-score_samples(x)`, so **higher means more abnormal**. sklearn's own contamination-based prediction is
also stored and reported for reference.

### Autoencoder (FR-06)
Dense Keras autoencoder `d → 32 → 16 → 6 → 16 → 32 → d`, with ReLU, a linear output, L2 = 1e-5, Adam (lr 1e-3), MSE loss,
batch 256, up to 60 epochs, and early stopping (patience 6) on validation normal records. It trains only on **normal**
training rows when labels exist (`train_on_normal_only`), otherwise on all rows ("predominantly normal").
Score = per-record mean of the **standardised** squared reconstruction errors: each feature's error is divided by its
mean error on the training rows, so naturally noisy features do not dominate (`error_weighting`, default
`standardized`; `uniform` = plain MSE). Optional Gaussian input noise turns it into a denoising AE (`noise_std`).
The exact architecture and training history are stored in each model's `metadata.json` and report.

### Hybrid fusion (FR-07, section 2.3)
```
x' = log1p(max(raw − p0.5_train, 0))                                 # default "log_sigmoid"
IF_norm, AE_norm = sigmoid((x' − median(x'_train)) / (T · IQR(x'_train)))   T = 2, in [0, 1]
                   (alternatives: "robust_sigmoid" without the log, "minmax" over training percentiles)
final = α · IF_norm + (1 − α) · AE_norm
suspicious  ⇔  final ≥ threshold
```
Normalisers are fitted on **training** scores only. Log-sigmoid is the default: the autoencoder's errors are heavy-tailed,
and without the log, robust-sigmoid pushes the most abnormal logins to exactly 1.0 (they can no longer be ranked) while
min-max puts the threshold near 0.03 (fragile on new data). See `docs/EXPERIMENTS.md`.

* **α** is searched on a grid (step 0.05) and the **threshold** over all candidate scores, maximising F1 on the
  **labelled validation split** (F2 or Youden's J are configurable). The IF and AE thresholds are tuned the same way,
  so the comparison is fair.
* **Without labels**, α = 0.5 and each threshold is the (1 − 5%) quantile of validation scores.
* α and the threshold can be fixed in the training config or overridden per detection run.
* Individual scores (raw and normalised) are kept for every record.

### Review level (lower severity, not an alert)
Each login ends up in one of three classes: **suspicious** (hybrid score ≥ threshold), **review**, or **normal**.
*Review* is for logins the hybrid model treats as normal but that happen at an hour the user almost never uses:
```
hour_surprise = −log( (Σ_h hist_user[h] · exp(−½ (circ_dist(hour, h + 0.5) / 1.5h)²) + 0.05) / (n_prior + 1) )
review  ⇔  not suspicious  ∧  established history  ∧  hour_surprise ≥ q_(1 − rate)(normal training logins)
```
* The threshold is calibrated on the training split. The default `review.target_rate` is 1%: about 1% of normal
  established training logins would reach it. 1% was chosen from the rate sweep in `docs/EXPERIMENTS.md`: 0.5%
  covers only a quarter of off-hours logins, and 2% doubles the list for the rest. Its value, the rate and the kernel width are stored with the model
  (`metadata.json → review`).
* Review never adds or removes an alert, so the hybrid's precision, recall and F1 are unchanged. It is reported
  separately (`evaluation.<split>.review_level`: items in Review, how many are labelled abnormal, recall of alert +
  Review together).
* The signal is not a model input. Feeding it to the models was tried and does not help (section 7).
* Set `{"review": {"enabled": false}}` in the training config to switch it off, or change `target_rate` to trade list
  length against coverage (table in `docs/EXPERIMENTS.md`). Models trained before this feature keep two classes.

### Training each model on its own, training logs and hand-over

**What to train** (`models`, dashboard "What to train", CLI `train --models`):

| Mode | Trains | Final score |
|---|---|---|
| `hybrid` (default) | Isolation Forest and autoencoder | `α · IF_norm + (1 − α) · AE_norm` |
| `isolation_forest` | Isolation Forest only | `IF_norm` |
| `autoencoder` | Autoencoder only | `AE_norm` |

A single-model version goes through the same split, normalisation, validation-chosen threshold, test evaluation,
report and registry as a hybrid, and can be activated for detection. The detector it does not have is stored as
empty (NULL), never as a placeholder number, and the dashboard hides it. Detection with an α override on a single
model is refused with HTTP 422, because there is no fusion weight.

**Training log.** Every model folder has `training.log`: each pipeline stage with a UTC timestamp, the autoencoder's
loss and validation loss per epoch (logged as each epoch finishes), the training device and why it was chosen, the
fusion or threshold decision, and the final test metrics. Dashboard: the log icon in the Model registry. API:
`GET /api/models/{v}/log`. Models trained before logs existed have none and say so.

**Handing a trained model to students.** Download icon in the registry (or `python -m app.cli export-model <v>`):
one zip with the model files, the evaluation report and charts, the training log, a README for the recipient and a
`manifest.json` with the SHA-256 of every file. The recipient uses "Import model" (or `app.cli import-model x.zip`):
the zip is checked before anything is written (only known file names, no paths or links, size limits, every checksum,
version name, supported feature schema), loaded once as a final check, and registered **inactive**. Two limits:

* Model files are Python pickles and Keras files, which can run code when loaded. The checksums prove the zip was not
  damaged or changed after export; they do not prove who made it. Import only bundles from people you trust (the
  import route is administrator-only).
* User baselines inside the model are keyed by pseudonymised tokens. They match the recipient's users only if both
  installations use the same `LAD_PSEUDONYM_KEY`; otherwise the import warns and every user starts as new.

**Hardware.** Measured on this Apple M5 Max (18 CPU cores, 40-core GPU, 64 GB):

* *GPU*: with Apple's `tensorflow-metal` (it needs TensorFlow 2.18), training this autoencoder on the GPU was about
  2× slower and, worse, wrong: validation loss 0.37–0.87 instead of ~0.16, test F1 0.18–0.62 instead of 0.91–0.94
  over three seeds, also with a matching Keras. A network this small (~5k weights) is dispatch-bound; the GPU only
  wins above ~1M weights (2.6× at 4.5M), far beyond what 34 input features need. So training runs on the CPU:
  `autoencoder.device` is `auto` (GPU only for networks ≥ 1M weights, never Apple Metal), `cpu`, or `gpu` (refused
  on Metal with an explanation). GPU training on NVIDIA/CUDA is not tested.
* *CPU and RAM*: the Isolation Forest uses all cores (`n_jobs=-1`). One autoencoder keeps only ~1 core busy, so the
  hyperparameter search trains its autoencoder candidates in parallel processes (`tuning.parallel_workers`, default
  one per performance core), each with its own copy of the data in RAM: 2.6× faster on 174k logins (44 s → 17 s),
  with identical results to the sequential search.

### Split and leakage control (section 6.1)
A chronological 60 / 20 / 20 train / validation / test split is used by default (random stratified is optional).
The preprocessor, both detectors and the score normalisers are fitted on **train**. α and the thresholds are chosen on
**validation**. All models are compared on the same untouched **test** split.

---

## 7. Evaluation (FR-10, sections 6.3-6.4)

For every model (IF, AE, hybrid) and split: precision, recall, F1, false-positive rate, accuracy, ROC-AUC, PR-AUC and the
confusion matrix. Each training run writes `artifacts/reports/<version>/report.md` with the charts that apply to it (a single model has no `alpha_search.png`; an Isolation-Forest-only model has no `ae_loss.png`):

`comparison.png`, `pr_curves.png`, `score_distributions.png`, `confusion_matrices.png`, `alpha_search.png`,
`ae_loss.png`, `activity_by_hour.png`.

Results with the default configuration (test split, mean over 3 synthetic organisations of 150 users × 90 days;
see `docs/EXPERIMENTS.md`):

| Model | Precision | Recall | F1 | FPR |
|---|---|---|---|---|
| Isolation Forest | 0.886 | 0.836 | 0.856 | 0.43% |
| Autoencoder | 0.997 | 0.897 | 0.944 | 0.01% |
| **Hybrid** | 0.994 | **0.902** | **0.946** | 0.02% |
| *v1 hybrid (before the model upgrade)* | *0.825* | *0.812* | *0.817* | *0.64%* |

The hybrid's F1 rose from 0.817 to 0.946, from the standardised autoencoder error and the extended features. With a
strong autoencoder, validation gives the AE almost all the weight (α = 0, 0, 0.1 over the 3 organisations), so the
hybrid equals the AE in two of them and beats it in one (F1 0.959 against 0.955). The hybrid's advantage is robustness:
without normal-only training labels the AE drops to F1 0.719 while the hybrid keeps 0.832. On the later, unseen month in
`data/samples` the hybrid reaches F1 0.958.

**Hyperparameter search** (`tuning.enabled`, CLI `--tune`, dashboard "Hyperparameter search") tries 8 Isolation Forest
and 6 autoencoder settings, each fitted on train and scored on labelled validation rows, and keeps the best; the test
split is never used. It is off by default because it did not help here: over 3 seeds the hybrid's ROC-AUC rose from
0.983 to 0.987 and PR-AUC from 0.936 to 0.940, but F1 fell from 0.946 to 0.938. A better validation ranking does not
guarantee a better F1 at the chosen threshold. Each model's report lists every candidate and its score.

**Off-hours logins and the Review level.** The alert catches only ≈ 2% of *odd-hour-only* logins (right device, IP and
location, unusual hour), and every change that raised this lowered overall F1. These logins go to the separate
**Review** list (section 6) instead: at the default 1% rate it covers 48% of them, and recall over all attacks rises
from 0.902 to 0.952 (test split). What was tried and the rate sweep are in `docs/EXPERIMENTS.md`.

See `docs/EXPERIMENTS.md` for multi-seed results, ablations and recall per attack scenario.
See `docs/UX_TESTING.md` for the persona and UI/UX test (six personas, accessibility, four screen sizes) and the bugs it found and fixed.
No accuracy is guaranteed in advance (section 11). Re-measure on real labelled data.

### Final results of the delivered models (16 Dec 2026)

Trained on `data/samples/train_logins.csv` (18,839 logins, 150 users; chronological 60/20/20 split), one model per
mode, all with seed 42 on the CPU. Test split: 3,768 logins, 133 abnormal.

| Version | Mode | Precision | Recall | F1 | FPR | ROC-AUC | Training time |
|---|---|---|---|---|---|---|---|
| `v20261216-173837-bd75` | Isolation Forest only | 0.962 | 0.759 | 0.849 | 0.11% | 0.991 | 2.3 s |
| `v20261216-173844-b25c` | Autoencoder only | 0.992 | 0.880 | **0.932** | 0.03% | 0.972 | 6.9 s |
| `v20261216-173834-277d` | Hybrid, with hyperparameter search (α = 0.05) | 0.923 | **0.895** | 0.908 | 0.28% | 0.983 | 17.7 s |

The tuned hybrid (`v20261216-173834-277d`) is the **active model**. Detection on the later, unseen month
(`data/samples/future_logins.csv`, 6,123 logins, 185 abnormal, 5 Apr – 5 May):

| Model | Precision | Recall | F1 | FPR | ROC-AUC | TP / FP / FN |
|---|---|---|---|---|---|---|
| Isolation Forest | 0.886 | 0.838 | 0.861 | 0.34% | 0.995 | 155 / 20 / 30 |
| Isolation Forest, scikit-learn's own cut-off | 0.636 | 0.935 | 0.757 | 1.67% | 0.995 | 173 / 99 / 12 |
| Autoencoder | 0.972 | 0.924 | 0.947 | 0.08% | 0.991 | 171 / 5 / 14 |
| **Hybrid (IF + AE)** | 0.961 | **0.935** | **0.948** | 0.12% | 0.991 | 173 / 7 / 12 |

The Review level marked a further 48 logins (0.78%) for review, without changing the suspicious/normal decision.

Conclusion: the hybrid clearly beats the Isolation Forest and roughly matches the autoencoder. It was best on the
unseen month (F1 0.948 against 0.947) and second on the test split (0.908 against 0.932), where the hyperparameter
search chose settings that ranked validation better but generalised slightly worse. With 133 and 185 abnormal logins,
a few logins either way move F1 by about 0.01. The difference between a threshold chosen on validation and
scikit-learn's own cut-off (F1 0.861 against 0.757) shows why section 6.2 asks for validated thresholds.

GPU check, same day, with the same pipeline and data: training the autoencoder on the 40-core Metal GPU took 7.0–9.9 s
against 3.6 s on the CPU, and reached autoencoder F1 0.667 and hybrid F1 0.837 against 0.936 for both on the CPU. The
models therefore train on the CPU (see "Hardware" in section 6).

Quality checks on this release: `make test-all` passed (ruff, mypy, bandit, ESLint, TypeScript; 295 backend tests at
95% coverage, 44 component tests, 10 browser tests) and `make audit` found no known vulnerabilities.

---

## 8. REST API

Every `/api` route requires administrator credentials: `Authorization: Bearer <JWT>` (what the dashboard sends, from
an email + password sign-in) or `X-API-Key: <admin key>` (scripts, CLI). Scripts can also get a token with
`curl -X POST localhost:8000/api/auth/token -H 'Content-Type: application/json' -d '{"api_key": "<admin key>"}'`.
Interactive docs are at `/docs`.
Errors are always JSON (`detail`, `request_id`): an unknown `/api/...` address answers 401 without credentials, like every
real route, and `404 {"detail": "Not found"}` with them.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness, database check, active model (503 when degraded) |
| POST | `/api/auth/login` | sign in with `{"email", "password"}` → access token (HS256 JWT, 60 min) + the account; open |
| POST | `/api/auth/token` | exchange the admin key for an access token (scripts); open |
| GET | `/api/me` | who is signed in (an account, or the API key) |
| POST | `/api/me/password` | change your own password (needs the current one; ends your other sessions; returns a fresh token) |
| GET / POST | `/api/accounts` | list accounts / add one (`email`, `name`, `password` of 10+ characters) |
| PATCH | `/api/accounts/{id}` | rename, enable / disable, or reset the password (disable and reset end that person's sessions) |
| GET | `/api/summary` | counts, active model, latest run, running jobs (dashboard shell) |
| POST | `/api/datasets` | upload CSV (multipart `file`, optional `name`) → validation report |
| POST | `/api/datasets/validate` | validate only, store nothing |
| POST | `/api/datasets/sample` | generate and store a labelled synthetic dataset |
| GET | `/api/datasets/sample.csv` | download a synthetic CSV |
| GET | `/api/datasets`, `/api/datasets/{id}` | list / details incl. validation report |
| GET | `/api/datasets/{id}/records` | browse stored (pseudonymised) records |
| DELETE | `/api/datasets/{id}` | delete dataset + its records and runs |
| POST | `/api/models/train` | `{dataset_id, config?, activate?, background?}` (409 if a background training is already running) |
| GET | `/api/models/default-config` | all tunable parameters with defaults |
| GET | `/api/models`, `/api/models/{v}` | registry / full metadata |
| GET | `/api/models/{v}/evaluation` | IF vs AE vs hybrid comparison, per-split metrics, α grid |
| GET | `/api/models/{v}/report`, `/report/{chart}.png` | markdown report and charts |
| GET | `/api/models/{v}/charts` | the chart files this model's report actually has (they differ by mode and labels) |
| GET | `/api/models/{v}/log` | training log (plain text) |
| GET | `/api/models/{v}/export` | zip for hand-over: model, report, training log, README, checksums |
| POST | `/api/models/import` | install such a zip (multipart `file`), inactive; 409 if the version exists, 422 if the zip fails a check |
| POST | `/api/models/{v}/activate` · DELETE `/api/models/{v}` | manage versions (the active model cannot be deleted: 409, activate another one first) |
| GET | `/api/models/{v}/users`, `/users/{token}` | behavioural baselines |
| POST | `/api/users/lookup` | real user ID → pseudonymous token |
| POST | `/api/detections` | `{dataset_id, model_version?, alpha?, threshold?, use_history?, background?}` |
| GET | `/api/detections`, `/api/detections/{id}` | runs (+ metrics if labelled) |
| GET | `/api/detections/{id}/dashboard` | overview, activity by hour/day/date, frequency, distributions, score histograms, top suspicious, evaluation |
| GET | `/api/detections/{id}/results` | filter by `classification`, `user_token`, `search` (token / masked IP), `split`, `history_status`, `min_score`; sort; paginate |
| GET | `/api/detections/{id}/results/{record_id}` | one scored login with reasons and the run's α / threshold |
| GET | `/api/detections/{id}/export.csv` | login report; `classification=suspicious\|review\|normal`, default suspicious only |
| GET | `/api/jobs`, `/api/jobs/{id}` | background jobs with persisted progress stages (`?kind=training\|detection`) |

Each result record contains the user token, timestamp, masked IP, location, device, browser, status, IF score (raw and
normalised), AE reconstruction error (raw and normalised), final score, classification, per-model flags, ground truth
(if any), **reasons** (e.g. *"first login from this country for the user"*, *"6 failed attempts in the preceding
24h"*), the AE's worst-reconstructed features and `hour_surprise`. `classification` is `suspicious`, `review` or
`normal`. Every suspicious record is labelled *"unusual behaviour - not a confirmed incident"*, and every Review
record *"lower severity - flagged for its unusual login hour"*.

---

## 9. Security & privacy (NFR 9.3)

* User IDs and IPs are **pseudonymised with a keyed HMAC-SHA256** at upload. The raw CSV is never written to disk, and
  the database, models, reports and API responses contain only tokens (`u_…`) and masked IPs (`203.0.113.x`).
  Administrators can map a known user ID to its token with `/api/users/lookup`.
* Keys live in `data/secrets/` (created with mode 0600) or come from `LAD_ADMIN_API_KEY` / `LAD_PSEUDONYM_KEY` /
  `LAD_JWT_SECRET`.
* All API routes are admin-only. **People sign in with an email and password** (`POST /api/auth/login`); every
  account is an administrator, added by another administrator (dashboard: Administration → Accounts) or with
  `make create-admin`. Passwords are at least 10 characters and are stored only as **salted scrypt hashes**
  (`hashlib.scrypt`, n=2^14, r=8, p=1); a wrong email and a wrong password give the same message, and unknown emails
  cost the same scrypt work, so neither the reply nor its timing reveals which emails exist. Nobody can disable their
  own account, and the last active account cannot be disabled. A public clone has **no default account or password**.
* **Sessions** are HS256 JWTs signed with the server's secret (`iss`, `sub`, `role`, `iat`, `nbf`, `exp`). A person's
  token carries their account's `token_version`, which a password change, a reset or a disable increments, so **those
  actions end the person's existing sessions at once**. Scripts can still use the admin key, directly or via
  `POST /api/auth/token`; those tokens carry a fingerprint of the key, so **rotating the key revokes them**.
  Tokens expire after `LAD_JWT_TTL_MINUTES` (60); changing `LAD_JWT_SECRET` (or deleting `jwt_secret.key`) revokes all.
  Unsigned (`alg: none`), tampered, expired, foreign-issuer and wrong-role tokens are rejected
  (`tests/integration/test_auth_jwt.py`).
* After 20 failed sign-ins, keys or tokens in 5 minutes a client gets HTTP 429 until the window passes
  (`tests/integration/test_accounts.py` covers sign-in, throttling, disable, reset and forged or stale tokens).
* Report file access is restricted to the model's report folder.
* Every response carries an `X-Request-ID` (also in error bodies), `X-Content-Type-Options: nosniff`, a strict
  Content-Security-Policy and `Referrer-Policy`; API responses are `Cache-Control: no-store`. Unhandled errors return
  a generic message (details only in the server log).
* The dashboard never stores the admin key: it keeps only the token, in `sessionStorage` for the current tab, sends it
  as a header (never in URLs) and signs out when it expires; downloads are fetched with the header and saved from
  memory. The project is single-administrator by design (PRD 3.2 puts user accounts, MFA and identity providers out of
  scope). All UI text is rendered by React (no raw HTML injection).

## 10. Configuration

| Env var | Default | Meaning |
|---|---|---|
| `LAD_ADMIN_API_KEY` | generated | admin key for `/api` |
| `LAD_PSEUDONYM_KEY` | generated | HMAC key (keep it stable, or tokens change) |
| `LAD_JWT_SECRET` | generated | signing key for dashboard access tokens |
| `LAD_JWT_TTL_MINUTES` | 60 | access-token lifetime |
| `LAD_DATA_DIR` | `./data` | SQLite + secrets |
| `LAD_ARTIFACTS_DIR` | `./artifacts` | models + reports |
| `LAD_MAX_UPLOAD_MB` | 100 | upload limit |
| `LAD_MIN_VALID_ROWS` | 50 | minimum valid rows to accept a dataset |
| `LAD_CORS_ORIGINS` | none | comma-separated origins, only if another origin calls the API directly |
| `LAD_API_URL` (frontend) | `http://127.0.0.1:8000` | backend the Next.js dev server proxies to |

ML parameters are in `TrainingConfig` (`GET /api/models/default-config`) and can be overridden per training request,
for example `{"dataset_id": 1, "config": {"isolation_forest": {"contamination": 0.03}, "fusion": {"alpha": 0.5}}}`.

Feature options worth knowing for real data (all under `features`):

| Option | Default | Meaning |
|---|---|---|
| `min_history` | 5 | prior logins before a user's personal baseline is trusted; below it, personal novelty features are neutral |
| `population_features` | off | add country / device rarity across all earlier logins, which needs no personal history |
| `exclude` | `[]` | drop features by name or group: `group:time`, `group:failure`, `group:session`, `group:population` |
| `include_categorical` | on | one-hot device / browser in addition to the novelty features |

`fusion.alert_rate` (default off) sets every alert threshold to flag that share of validation logins instead of
maximising `threshold_metric`; use it when there are too few labelled attacks for a stable F1 optimum.

`configs/rba.json` is a ready-made preset for data where most users have little history (CLI: `train --config`;
dashboard: Models → Feature signals → "Thin user history"). Uploads where most logins have little history get a
warning that points to it.
See docs/DATASET_RBA.md for why each setting is there.

## 11. Acceptance criteria coverage

| AC | Covered by |
|---|---|
| AC-01 / AC-02 | `data/validation.py`; `tests/unit/test_validation.py`, `integration/test_acceptance.py::test_ac01…`, `test_ac02…` |
| AC-03 / AC-04 | `features/`; `tests/unit/test_features.py` |
| AC-05 … AC-09 | `ml/`, `pipeline/`; `integration/test_acceptance.py::test_ac04_to_ac09…` |
| AC-10 | `services/analytics.py` + `frontend/` (Overview, Detections, User baselines); `integration/test_acceptance.py::test_ac10_dashboard` |
| AC-11 / AC-12 | `evaluation/`, `pipeline/training.py`; `integration/test_acceptance.py::test_ac11_ac12…`, `docs/EXPERIMENTS.md` |

Environment: Python 3.12, TensorFlow 2.20, Keras 3.16, scikit-learn 1.6, FastAPI 0.168 (pinned in `backend/requirements.txt`);
Node 22, Next.js 16.5, React 19.3, TypeScript 5.9 (pinned in `frontend/package.json`).
