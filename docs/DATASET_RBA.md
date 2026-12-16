# Real-world test data: the RBA login data set

The synthetic generator (`app/data/synthetic.py`) knows exactly which attacks it planted, so on its own it can
only show that the pipeline finds what it was built to find. To test on independent data, this project uses
the public **Login Data Set for Risk-Based Authentication** (Wiefling, Jørgensen, Thunem, Lo Iacono, 2022).

| | |
|---|---|
| Source | Zenodo, https://zenodo.org/records/6782156 (no account needed). The same file is on Kaggle as `dasgroup/rba-dataset` |
| Licence | CC BY 4.0 (attribution kept in `backend/tests/fixtures/README.md`) |
| Content | 31,269,264 login attempts of 4,304,857 accounts at a Norwegian single sign-on service, 3 Feb 2020 – 28 Feb 2021 |
| Labels | `Is Account Takeover`, set by the service's incident-response team (141 rows); `Is Attack IP`, IP found in a known-attacker list (3.1M rows) |
| Caveat | Values are **synthesised** from the real logs: IPs, user agents, timestamps and RTTs were regenerated while keeping the statistics the authors needed. Fine for research and testing, not a production benchmark |

## Reproduce

```bash
# download rba-dataset.zip (1.1 GB) from Zenodo or Kaggle into data/external/ and unzip it (9 GB CSV)
cd backend
python scripts/explore_rba.py profile                                    # ~2 min, one streaming pass
python scripts/explore_rba.py subset --fraction 0.25 --prefix rba_large  # ~2 min -> rba_large_train / _future.csv
export LAD_MAX_UPLOAD_MB=3000
python -m app.cli upload ../data/external/rba_large_train.csv            # ~1 min, 3.3M rows
python -m app.cli upload ../data/external/rba_large_future.csv
python -m app.cli train --dataset 1 --config ../configs/rba.json         # ~8 min on CPU
python -m app.cli detect --dataset 2                                     # ~3 min
python scripts/explore_rba.py attack-ip --db ../data/login_anomaly.db --run 1 --csv ../data/external/rba_large_train.csv
```

The upload warns that 67% of logins (and 72% of the takeovers) come from users with fewer than 5 earlier logins, and
points to the preset. The training form in the dashboard has the same preset ("Feature signals → Thin user history").

## 1. What the full data looks like (`profile`)

- **One account makes 44.9% of all rows** (14.0M logins; the next has 70k). These are service, shared or bot accounts.
- **History is thin:** median 2 logins per account, 90th percentile 9. Only 367,923 accounts have 10 or more.
- **Logins succeed only 40% of the time overall**, because the big accounts above mostly fail. Ordinary accounts succeed about 82% of the time.
- **Missing data:** RTT is 96% empty, and region and city are 45% unknown (`-`). Device type is empty in 1,526 rows.
- **Placeholder values from the synthesis:** 23% of IPs are in `10.0.0.0/8`, and 4.7% of ASNs are ≥ 500,000.
- **All 141 takeovers fall between Feb and 23 Nov 2020; there are none in Dec 2020 – Feb 2021.** A chronological split of the whole year would therefore leave the test set with no takeovers.
- **Takeovers look different from normal traffic:** 79 of 141 come from Romania (normal traffic is 78% Norway), 120 of 141 are desktop (normal traffic is mostly mobile), and 140 of 141 succeed.

## 2. The test sample (`subset`)

- **Accounts:** all 138 takeover victims, plus a uniform random 25% (seed 42) of every other account with at most
  1,000 logins (1,076,174 accounts). The cap leaves out only service, shared and bot accounts; no victim has more
  than 544 logins. Victims and normal accounts are drawn under the same rule (see section 5 for why that matters).
- **`rba_large_train.csv`:** every login of those accounts from Feb to Nov 2020. 3,318,984 rows, 883,763 accounts,
  all **141 takeovers** (1 in 23,500 logins, close to the full data's rate), 259,034 attack-IP rows.
- **`rba_large_future.csv`:** the same accounts from Dec 2020 to Feb 2021. 965,169 rows with no takeovers, used to
  measure the alert volume on later, unseen data.
- **Original column names are kept**, so the upload path is tested on a real header.

The chronological 60/20/20 split puts 86 takeovers in train, 33 in validation and 22 in test (663,797 logins each
for validation and test). More data cannot add takeovers: all 141 in the data set are already in the sample.

## 3. Problems the real data exposed, and the fixes

**1. Columns were matched in file order, not by priority.** In the RBA header, `User Agent String` comes before `Browser Name and Version`, so it became the browser. In this data almost every login has a unique UA string, so "previously unseen browser" fired on nearly every login. Likewise `OS Name and Version` became the device instead of `Device Type`. **Fix:** `resolve_columns` now tries each field's aliases in priority order.

**2. RTT was read as session length.** The alias `round_trip_time_ms` mapped network latency onto `session_duration`. **Fix:** alias removed.

**3. New accounts looked extra-normal.** Below `min_history`, every personal baseline feature is set to 0, which is the "usual" value. 72% of takeovers happen while the user has fewer than 5 prior logins, so most takeovers scored at or below ordinary logins: with default settings test ROC-AUC is 0.50 on the fair sample (0.41 on the first, biased one). **Fix, part 1:** two population-level features (feature schema v3), `country_global_rarity` and `device_global_rarity`. Each is the surprise (−log share) of the value among all earlier logins to the service, so it needs no personal history. They are **opt-in** (`features.population_features`): on the synthetic benchmark, where every user has a long history, they lower hybrid F1 from 0.946 to 0.930 by adding false alarms (docs/EXPERIMENTS.md), so they are enabled by the RBA preset, not by default. **Fix, part 2:** the `configs/rba.json` preset sets `min_history = 1`, so personal novelty applies from a user's second login.

**4. Some signals are unreliable in this data.** The synthesis randomised timestamps, and failed attacks are labelled "normal". **Fix:** a new `features.exclude` setting takes feature names or groups (`group:time`, `group:failure`, `group:session`, `group:population`). The preset drops the time and failure groups, plus the one-hot device and browser columns.

All four are covered by tests (`tests/unit/test_data_layer.py`, `tests/unit/test_population_features.py`, `tests/integration/test_real_data.py`, the last using a 1,208-row slice of the real file).

## 4. Results (fair sample, 3.3M logins)

The preset was designed on the validation split of the first sample (section 5) and then run unchanged here; test
splits were read only afterwards.

| Configuration | ROC-AUC validation (IF / AE / hybrid) | ROC-AUC test (IF / AE / hybrid) |
|---|---|---|
| Project defaults | 0.54 / 0.61 / 0.60 | 0.46 / 0.52 / 0.50 |
| **`configs/rba.json`** | 0.82 / 0.82 / 0.82 | **0.84** / 0.82 / **0.84** |

With defaults the models rank takeovers no better than chance. With the preset the ranking is good, but the
fusion picked **α = 1, so the hybrid is the Isolation Forest alone**: on this data the hybrid does not beat the best
single model (on the synthetic benchmark it does; docs/EXPERIMENTS.md).

**Threshold: alert budget.** With 33 validation takeovers an F1 optimum is unstable, so the preset sets
`fusion.alert_rate = 0.02` (each threshold flags the top 2% of validation scores; α is still tuned on labels):

| | Logins | Alerts | Takeovers caught | Precision |
|---|---|---|---|---|
| Validation | 663,797 | 13,276 (2.0%) | 20 of 33 (61%) | 0.15% |
| Test | 663,797 | 14,355 (2.2%) | **13 of 22 (59%)** | 0.09% |
| Later months (no takeovers) | 965,169 | 17,226 (1.8%) | – | – |

On the test split 1 alert in 1,100 is a takeover, against a base rate of 1 in 30,000: a 27× lift, but far too many
alerts to act on one by one. That is about 190 alerts a day for 1.08M accounts, so in practice this ranks logins for
step-up authentication (an extra check) rather than for manual review. The Review level held 5,846 test logins and
caught no takeover, so on this data it adds work without value; its signal (login hour) is a group the preset ignores.

**Second label: "Is Attack IP"** (logins from IPs the service saw in credential-stuffing attacks; 8.2% of test rows,
45% of them failed). Hybrid ROC-AUC is **0.43 on test and 0.45 on the later months, slightly worse than random**;
alerts contain 7% attack-IP logins against a base rate of 8–10%. The preset does not detect these logins. That is
expected: it ignores failed-login signals, and the models look at one account's behaviour, not at one IP attacking
many accounts.

**Run time on this Mac (M5 Max, CPU only):** upload 64 s; training 8 min (autoencoder 3.2 min of it); detection on
965k logins 2.6 min. The autoencoder (34 inputs, about 3,000 weights) is too small to gain from the GPU.

**Synthetic benchmark check.** The preset does not change the defaults (synthetic hybrid F1 stays 0.946). On the
synthetic data, where time and failure patterns *are* real signals, the RBA preset drops to F1 0.74 (docs/EXPERIMENTS.md). A configuration
has to fit its data, which is why this is a preset and not the default.

## 5. Sampling bias in the first sample, and what changed

The first sample drew 6,000 normal accounts **with at least 10 logins**, but kept every victim whatever their count.
59% of victims (82 of 138) have fewer than 10 logins in the whole year, so in that sample "user with few logins"
nearly meant "victim". This was found while sizing the large run, and the sampler now draws everyone under one rule.

| | First sample (biased) | Fair sample |
|---|---|---|
| Logins / accounts | 93,227 / 5,989 | 3,318,984 / 883,763 |
| Logins from users with < 5 earlier logins | 31% | 67% |
| Takeover base rate | 1 in 660 | 1 in 23,500 |
| Preset, test ROC-AUC | 0.84 | **0.84** |
| Preset, test takeovers caught at 2% budget | 13 of 22 | 13 of 22 |
| Preset, test precision | 3.2% | **0.09%** |
| "Is Attack IP", test ROC-AUC | 0.67 | **0.43** |

The takeover ranking survived the correction. The precision did not: the first sample had about 35 times too many
victims, which inflated precision by the same factor. The attack-IP signal did not survive either, so the earlier
claim that alerts were "3–6× richer in attack IPs" was an artefact and is withdrawn.

**Limits.**
- **Small samples:** with 22 test takeovers, each recall figure above is uncertain by roughly ±10 points.
- **Synthesised values:** the IPs and user agents were regenerated, so "new IP" and "new browser" fire on many normal logins. Real logs would make those novelty signals much cleaner than they are here.
- **Unsupervised by design:** the models never see a takeover label. Labels are used only to tune α and the threshold on validation, and to report metrics.
