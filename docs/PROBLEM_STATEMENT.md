# Problem statement

> The increasing risk of unauthorized access and cyber threats makes detecting abnormal user login behavior a
> challenging task. Traditional login security systems primarily rely on usernames, passwords, and predefined security
> rules, which may not effectively identify suspicious access patterns or previously unknown threats. The proposed
> framework introduces a machine learning approach that analyzes user access data and behavioral patterns to identify
> deviations from normal login behavior and detect abnormal activities. A hybrid machine learning model combining
> Isolation Forest and Autoencoder is proposed to improve anomaly detection. Isolation Forest identifies unusual login
> activities by detecting data points that differ significantly from normal user behavior, while the Autoencoder learns
> normal access patterns and identifies anomalies based on reconstruction error. The outputs of both techniques are
> combined using an anomaly-score fusion mechanism to generate a final abnormality score and identify potentially
> suspicious login activities. The effectiveness of the proposed framework will be evaluated using appropriate anomaly
> detection metrics, including precision, recall, F1-score, and false-positive rate, and compared with individual
> baseline models. This framework aims to provide an automated, context-aware, and intelligent approach to user login
> monitoring, helping organizations detect potential unauthorized access, strengthen access security, and reduce the
> risk of account compromise.

The full requirements are in `docs/requirements/` (PRD). The audit below maps every claim of the statement to the code
that implements it and to the evidence that it works.

## Audit: how each claim is covered

Audited on 17 December 2026 against the delivered code and the two models trained on real login data (RBA and LANL;
no synthetic data in training or evaluation). "Covered" means the claim is implemented and there is evidence;
where the evidence is weaker than the claim, the row says so.

| # | Claim in the statement | Where it is implemented | Evidence on real data | Verdict |
|---|---|---|---|---|
| 1 | "analyzes user access data and behavioral patterns to identify deviations from normal login behavior" | `app/features/extractor.py`: per-user baselines (usual hours and days, known devices, IPs, locations, failure rate), each feature computed only from earlier logins | 884k RBA accounts and 1,080 LANL users get their own baseline; the features are causal (unit test, and bit-identical output when later rows are added) | Covered |
| 2 | "may not effectively identify … previously unknown threats" (so: no rules, no attack signatures) | Both detectors are unsupervised: `app/ml/isolation_forest.py` fits without labels, `app/ml/autoencoder.py` fits on normal logins | Neither model ever saw a takeover or red-team label, yet both rank them far above normal logins (test ROC-AUC 0.93–0.98) | Covered |
| 3 | "Isolation Forest identifies unusual login activities by detecting data points that differ significantly from normal" | `app/ml/isolation_forest.py` (scikit-learn `IsolationForest`; score oriented so higher = more abnormal) | Test ROC-AUC 0.981 (RBA), 0.968 (LANL) | Covered |
| 4 | "the Autoencoder learns normal access patterns and identifies anomalies based on reconstruction error" | `app/ml/autoencoder.py` (Keras dense autoencoder, trained on normal rows, early stopping on validation loss; score = standardised reconstruction error) | Test ROC-AUC 0.975 (RBA), 0.928 (LANL) | Covered |
| 5 | "outputs of both techniques are combined using an anomaly-score fusion mechanism to generate a final abnormality score" | `app/ml/fusion.py`: both scores normalised to [0, 1], final = α·IF + (1 − α)·AE, α and the threshold set on validation | Recomputing α·IF + β·AE from the stored scores reproduces every stored final score (maximum difference 0); α = 0.5 in both delivered models | Covered |
| 6 | "identify potentially suspicious login activities" | `app/pipeline/core.py`: final score against the threshold → Normal / Suspicious, with the contributing reasons (`app/pipeline/explain.py`) | 0 logins classified against their threshold; later unseen periods: 0.44% (RBA) and 0.65% (LANL) flagged with a 0.5% budget | Covered |
| 7 | "evaluated using … precision, recall, F1-score, and false-positive rate" | `app/evaluation/metrics.py`; reported per model and split in every model's `report.md` and in the dashboard | README section 7; `models/rba/report.md`, `models/lanl/report.md` | Covered |
| 8 | "and compared with individual baseline models" | `app/pipeline/training.py`: all three approaches scored on the same test rows | Same 497,848 (RBA) and 631,878 (LANL) test logins for IF, AE and hybrid | Covered |
| 9 | "A hybrid … is proposed to **improve** anomaly detection" | – | RBA: hybrid is best by ROC-AUC (0.983 vs 0.981 / 0.975) and at a 2% budget (12 of 13 vs 11 / 7), equal at the configured threshold. LANL: hybrid catches most at the configured threshold (14 vs 12 / 7) but has lower ROC-AUC than the Isolation Forest (0.949 vs 0.968) | **Partly.** The hybrid is never worse than the weaker model and at least matches the better one on RBA; it does not consistently beat the Isolation Forest. With 13 and 37 test attacks the differences are within chance |
| 10 | "automated, context-aware, and intelligent approach to user login monitoring" | Upload → validate → features → both models → fusion → classification → dashboard, with no manual step (`make train-rba`); context = time, frequency, failures, IP, location, device, browser, session, service-wide rarity, device fan-out | 9 of the 9 proposed features of the requirements exist; each data set uses the ones it supports | Covered |
| 11 | "helping organizations detect potential unauthorized access … reduce the risk of account compromise" | Detections screen, reasons per alert, CSV export, Review level | Real takeovers and red-team logins are 65–92× more frequent among the alerts than among all logins | **Covered as decision support, with a limit:** see below |

## What the numbers do and do not show

- **Ranking works on real attacks.** At a 2% alert budget the hybrid catches 12 of 13 RBA account takeovers; the 632
  highest-scored LANL test logins hold 8 red-team logins (216× chance).
- **Precision and F1 are low (0.2–0.4% and under 0.01).** That is the base rate, not a defect to tune away: attacks are
  1 in 38,296 logins (RBA) and 1 in 17,078 (LANL), so even a perfect model alerting on 0.5% of logins would stay under
  0.5% and 1.2% precision. The output suits an automatic extra check on the flagged logins, not a person reading
  every alert. Anyone presenting this project should quote ROC-AUC, recall at a stated alert budget and the lift, and
  explain the base rate, rather than F1.
- **About half of the attacks are missed at the configured budget** (7 of 13 on RBA, 23 of 37 on LANL). A login
  with stolen credentials from the victim's usual country and device, or from a machine the account already uses, looks
  normal to a behavioural model.
- **The test sets are small.** 13 and 37 attacks: recall is uncertain by about ±14 and ±8 points.

## Overfitting and underfitting

Checked with `backend/scripts/fit_check.py` (autoencoder training loss against validation loss; ROC-AUC on train,
validation and test). RBA: no sign of either. LANL: no memorisation (validation loss below training loss) but a
0.02–0.05 ROC-AUC drop from train to test, caused by the attack changing over the month. The first LANL autoencoder
was underfitted (stopped after 8 epochs, caught no test attack) and was replaced. Numbers: README section 7.

## What is fixed in code rather than learned (disclosed)

- **Feature choice per data set** (`configs/rba_tuned.json`, `configs/lanl.json`) was made by people, from
  measurements on training and validation data only. The test splits were not used for any choice.
- **The alert budget (0.5%)** is an operating decision. It was picked on RBA validation data (the same 17 of 25 validation
  takeovers as a 1% budget; 2% adds two) and reused unchanged for LANL.
- **LANL has no label-based tuning:** its validation split holds one attack, so α is fixed at 0.5 and the
  hyperparameters come from RBA and from the training-split attacks.
- **Wording thresholds in `app/pipeline/explain.py`** (for example "hour rarity ≥ 0.9" to print "login at an hour the
  user rarely uses") decide only which reason texts are shown. They do not affect any score or classification.
- **RBA is not raw data:** its authors re-synthesised IPs, user agents and timestamps from the real logs, keeping the
  statistics. LANL is raw apart from de-identification.
- **The login generator** (`app/data/synthetic.py`) remains for the automated tests and the dashboard's demo button.
  No delivered model and no number in this audit comes from it.
