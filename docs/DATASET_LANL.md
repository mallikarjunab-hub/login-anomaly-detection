# Real-world test data 2: the LANL authentication data set

The second, independent check of the framework, on data where **nothing is synthesised**.

| | |
|---|---|
| Source | Los Alamos National Laboratory, "Comprehensive, Multi-Source Cyber-Security Events" (A. D. Kent, 2015), https://csr.lanl.gov/data/cyber1/ (the download form asks for an email address) |
| Licence | Released to the public domain (CC0) by LANL |
| Content | 58 consecutive days of de-identified events from LANL's corporate network. `auth.txt.gz`: 1.05 billion authentication events. `redteam.txt.gz`: 749 authentication events made by a red team with compromised credentials |
| Labels | A login is an attack if it is in `redteam.txt` (exact match on time, user, source computer and destination computer) |
| Not used | `proc.txt.gz` (processes), `flows.txt.gz` (network flows) and `dns.txt.gz` (name lookups) are not login events. They are kept in `data/external/lanl/` but the login model has no honest use for them |

## Reproduce

```bash
# put auth.txt.gz and redteam.txt.gz in data/external/lanl/
gzip -dc data/external/lanl/auth.txt.gz | LC_ALL=C grep -E '^[0-9]+,U[0-9]+@DOM1,' > data/external/lanl/auth_users.txt   # ~4 min, 21 GB
cd backend
python scripts/explore_lanl.py profile                 # ~3 min, one streaming pass
python scripts/explore_lanl.py subset --fraction 0.1   # ~2 min -> data/external/lanl_train.csv + lanl_future.csv
cd .. && make train-lanl                               # upload, train, score the later weeks, fit check, budget table
```

## 1. What the data looks like (`profile`)

- **329.5 million events come from user accounts** (`U…@DOM1`); the rest are computer and system accounts.
- **123.6 million of those are logons** (`LogOn`) by 10,617 users. The other events (`LogOff`, Kerberos `TGS` / `TGT`,
  `AuthMap`, screen lock) are bookkeeping of the same sessions and are left out.
- **Logons are machine-heavy:** 98% are `Network` logons, the median user has 5,264 in 58 days, and one account has
  8.2 million. 99.5% of all user-account events succeed.
- **Red team:** 749 events, 715 unique, by 104 accounts, all between day 1 and day 29. 676 match a logon exactly; all
  are network logons and all but one succeeded. **Almost all come from one computer** (`C17693`), which signs in
  as one account after another; two other computers (`C19932`, `C22409`) make the rest.
- **No IP address, location, browser or session length**, and time is published as seconds from an undisclosed start.

## 2. Field mapping and sample (`subset`)

Only what the data really contains is mapped; nothing is invented.

| Project field | LANL field |
|---|---|
| `user_id` | source user, e.g. `U66@DOM1` |
| `timestamp` | a fixed anchor date + the published seconds. Intervals and hours of day are exact relative to the data's own start; the calendar date and weekday are not real |
| `device` | source computer, the machine the user signs in from |
| `login_status` | `Success` / `Fail` |
| `label` | 1 if the event is in `redteam.txt` |

The destination computer is not mapped (the project has no field with that meaning).

**Sample.** Every user with at most 100,000 logons in the 58 days (the cap removes service-like accounts and applies
to victims too), then all remaining red-team victims plus a uniform random 10% (seed 42) of the other users:
1,043 sampled users + 86 victims. Because victims are all kept, they are over-represented 10×; precision is
corrected for that below.

- **`lanl_train.csv`:** days 0–29, 4,910,907 logons. The upload removes 698,389 exact duplicates (the same user,
  second, computer and outcome, i.e. one sign-in fanned out to several destinations), leaving **4,212,518 logins of
  1,080 users with 541 red-team logins** (1 in 7,800).
- **`lanl_future.csv`:** days 30–57, the same users, 4,317,090 logins after duplicate removal, no red-team events.

## 3. Split and the label problem

Chronological 70 / 15 / 15, the same as for RBA: train 2,948,762 logins (days 0–21), validation 631,878
(days 21–26), test 631,878 (days 26–29).

The red team was most active in the second week, so the attacks fall **503 in train, 1 in validation, 37 in test**.
One validation attack cannot tune anything. The model is therefore set up the way it would be in a company that has
no labels at all:

- the threshold is an **alert budget** (the top 0.5% of validation scores, the same budget as for RBA);
- the fusion weight is fixed at α = 0.5, both models counting equally;
- no hyperparameter search on LANL labels. The Isolation Forest uses the setting the search chose on RBA (300 trees);
- the attack labels are used **only to report** results on the test split.

Design decisions that needed labels used the 503 training-split attacks, which the autoencoder never trains on (it
learns from normal logins only). The test split was not used for any decision.

## 4. What the data exposed, and the fixes

**1. Feature extraction was quadratic for busy accounts.** The count of logins in the last hour scanned the user's
whole 24-hour window for every login. With a few logins a day that is nothing; with thousands a day it took 8.6 of
every 10.6 seconds. The window is in time order, so the count now stops at the first login outside the hour.
Extraction of 4.2 million logins fell from 37 minutes to about 3, with bit-identical features (checked on 400,000
logins of each real data set).

**2. The strongest attack signal did not exist.** Measured one signal at a time on the training split (ROC-AUC):
`device_rarity` 0.96, `device_global_rarity` 0.89, `failed_long_window` 0.76, `device_change` 0.74; every time-of-day
signal 0.49–0.53. With all signals the first model ranked well (test ROC-AUC 0.90) but caught 3 of 37 test attacks
at a 1% budget. What marks this attack is **one computer signing in as many accounts**, and the project only had
that signal for IP addresses. New opt-in feature (schema v4, `features.device_fanout`):
`device_users_long_window`, the number of *other* accounts that signed in from the same device in the last 24 hours.
It is off by default because it only makes sense when the device column identifies one machine, not a device type
such as "mobile".

| Signals given to the Isolation Forest (600,000 training-split logins + all 503 attacks) | ROC-AUC | Attacks in the top 1% | Top 0.1% |
|---|---|---|---|
| All signals | 0.89 | 24–26 of 503 | 2–3 |
| Device signals | 0.92 | 54 | 0 |
| **Device rarity (personal and service-wide) + device fan-out (chosen)** | **0.99** | 395–414 | 110–185 |

**3. The autoencoder's bottleneck was too wide.** With 3 input signals, a 2-unit bottleneck lets the network copy
almost anything, attacks included: it ranked attacks at 0.95 but caught 29 of the 503 training-split attacks at the
0.5% budget. With a **1-unit bottleneck** (3 → 8 → 1 → 8 → 3, 84 weights) it catches 371, and the hybrid catches
395 against 384 for the Isolation Forest alone.

The preset is `configs/lanl.json`.

## 5. Results

**Test split** (631,878 logins of days 26–29, 37 red-team logins, 1 in 17,078), at the 0.5% alert budget:

| Model | ROC-AUC | Precision | Recall | F1 | False-positive rate | TP / FP / FN |
|---|---|---|---|---|---|---|
| Isolation Forest | **0.968** | 0.39% | 32% | 0.0078 | 0.48% | 12 / 3,030 / 25 |
| Autoencoder | 0.928 | 0.34% | 19% | 0.0067 | 0.32% | 7 / 2,043 / 30 |
| **Hybrid (IF + AE)** | 0.949 | 0.39% | **38%** | 0.0078 | 0.56% | **14** / 3,537 / 23 |
| *First model (all signals), 1% budget* | *0.904* | *0.04%* | *8%* | *0.0008* | *1.17%* | *3 of 37 caught* |

Attacks caught at other budgets (ranking only, no threshold):

| Alert budget | Alerts | Isolation Forest | Autoencoder | Hybrid | Hybrid lift over random |
|---|---|---|---|---|---|
| 0.1% | 632 | 8 | 0 | 8 | 216× |
| 0.2% | 1,264 | 8 | 6 | **10** | 135× |
| 0.5% | 3,159 | 14 | 7 | 12 | 65× |
| 1% | 6,319 | 19 | 11 | 19 | 51× |
| 2% | 12,638 | 21 | 19 | 20 | 27× |
| 5% | 31,594 | 26 | 21 | 22 | 12× |

**Later weeks** (4,317,090 logins of days 30–57, no red-team events): 28,127 flagged (0.65%), close to the 0.5%
budget four weeks after training ended.

**Precision corrected for the sample.** Victims are 10× over-represented, so the false alarms of the other users are
weighted 10× to estimate the whole population: hybrid precision 0.058% (1 alert in 1,700) and false-positive rate
0.45%; Isolation Forest 0.055%; Autoencoder 0.050%.

**How to read this.**
- The framework finds a real red-team campaign in real enterprise logins without ever seeing a label: the 632
  highest-scored test logins contain 8 red-team logins, 216 times more than chance.
- **The hybrid does not clearly beat the Isolation Forest here.** At the configured threshold it catches 14 against
  12, and it is ahead at the 0.2% budget, but its ROC-AUC is lower (0.949 against 0.968) and it is behind at 0.5%,
  2% and 5%. With 37 test attacks, two attacks either way are within chance.
- More than half of the test attacks are missed at any budget a team could work through. A red-team login from a
  machine the account has used before looks like the account's normal behaviour to this model.

## 6. Overfitting / underfitting check

| | Train | Validation (1 attack) | Test |
|---|---|---|---|
| Autoencoder loss | 0.172 | 0.152 | – |
| ROC-AUC, Isolation Forest | 0.992 | – | 0.968 |
| ROC-AUC, Autoencoder | 0.979 | – | 0.928 |
| ROC-AUC, Hybrid | 0.990 | – | 0.949 |

- **The autoencoder did not memorise the data:** its validation loss is 12% *below* its training loss, and 84 weights
  cannot memorise 2.9 million logins.
- **There is a real train-to-test drop** of 0.02 (Isolation Forest), 0.04 (hybrid) and 0.05 (autoencoder);
  `scripts/fit_check.py` flags the last one, which is just over its 0.05 rule. The cause is the attack changing, not
  the model memorising: in the test period about a quarter of the red-team logins come from a second computer that
  made only 8 of the 503 earlier ones, and after three weeks the main attacker computer has itself become part of the history the models
  learned from (the Isolation Forest trains on all training logins, attacks included, because in real use nobody
  knows which they are).
- **No underfitting:** every model is far above 0.5 on every split. The first autoencoder (2-unit bottleneck) *was*
  underfitted: early stopping ended it after 8 epochs and it caught none of the test attacks.

## 7. Limits

- **One campaign, few test attacks.** 37 test attacks by one red team; recall figures are uncertain by about ±8 points.
- **No tuning on this data.** One validation attack; settings come from RBA and from the training-split attacks.
- **No IP, location or browser,** so 3 of the 9 proposed features of the requirements document (IP, location and browser change) are absent here. RBA
  covers those (docs/DATASET_RBA.md).
- **Sample, not the full population:** 1,129 of 10,617 users, with the precision correction above.
