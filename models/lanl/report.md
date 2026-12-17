# Model evaluation report: `v20261217-062252-d4fc`

Created 2026-12-17T06:23:53.856799+00:00 from dataset #5 (4212518 login records, 1080 users, labels: yes).

> Scores indicate **behavioural abnormality**, not confirmed malicious activity.

Trained models: **Hybrid (Isolation Forest + Autoencoder with score fusion)**.

## 1. Data split (leakage-free)
Strategy: **chronological**. Preprocessing, Isolation Forest, the Autoencoder and the score normalisers are fitted on *train* only; fusion weight and thresholds are chosen on *validation*; all models are compared on *test*.

| split | records | from | to |
|---|---|---|---|
| train | 2948762 | 2015-01-05T00:00:02 | 2015-01-26T15:02:38 |
| validation | 631878 | 2015-01-26T15:02:38 | 2015-01-31T13:33:36 |
| test | 631878 | 2015-01-31T13:33:36 | 2015-02-03T23:59:58 |

Autoencoder training rows (normal only when labelled): 2948259.

## 2. Contextual features
Numeric: `device_rarity`, `device_global_rarity`, `device_users_long_window`

Categorical (one-hot): none

Model input dimension: 3. Users with fewer than 5 prior logins have baseline-dependent features neutralised (handled separately, not auto-flagged).

## 3. Models
### Isolation Forest
| parameter | value |
|---|---|
| algorithm | sklearn.ensemble.IsolationForest |
| n_estimators | 300 |
| max_samples | auto |
| max_samples_effective | 256 |
| contamination | auto |
| max_features | 1.0000 |
| score_orientation | raw = -score_samples(x); higher means more abnormal |

### Autoencoder
| parameter | value |
|---|---|
| framework | TensorFlow / Keras |
| trained_on | CPU |
| device_choice | auto: CPU (no GPU visible to TensorFlow; 84 weights) |
| architecture | 3 -> 8 -> 1 -> 8 -> 3 |
| activation | relu |
| output_activation | linear |
| dropout | 0.0000 |
| l2 | 0.0000 |
| optimizer | Adam(lr=0.001) |
| loss | mean squared error |
| batch_size | 256 |
| max_epochs | 60 |
| epochs_run | 60 |
| early_stopping_patience | 6 |
| final_train_loss | 0.1720 |
| final_val_loss | 0.1520 |
| parameters | 84 |
| trained_on_normal_only | True |
| score | mean squared reconstruction error per record, each feature divided by its mean training error |
| error_weighting | standardized |
| input_noise_std | 0.0000 |
| loss_history | {'loss': [0.347973, 0.227998, 0.227306, 0.20031, 0.177076, 0.175447, 0.174864, 0.174438, 0.174104, 0.173841, 0.173613, 0.173428, 0.17328, 0.17316, 0.173053, 0.172964, 0.172889, 0.17282, 0.172755, 0.172704, 0.172656, 0.172614, 0.172575, 0.172536, 0.172507, 0.172477, 0.172448, 0.172426, 0.172399, 0.172382, 0.172361, 0.172342, 0.172325, 0.172307, 0.172296, 0.172279, 0.172269, 0.172232, 0.17221, 0.172196, 0.172179, 0.172166, 0.172154, 0.172146, 0.172142, 0.172127, 0.172116, 0.172108, 0.172101, 0.172092, 0.172083, 0.172078, 0.172075, 0.172059, 0.172056, 0.172054, 0.172048, 0.172041, 0.172034, 0.172035], 'val_loss': [0.194703, 0.194544, 0.194556, 0.156854, 0.154063, 0.153411, 0.153164, 0.152974, 0.152844, 0.153052, 0.153082, 0.152989, 0.153049, 0.152846, 0.152784, 0.152946, 0.152752, 0.152807, 0.152821, 0.152719, 0.152763, 0.15253, 0.152577, 0.152772, 0.152508, 0.152559, 0.152509, 0.152508, 0.15251, 0.152471, 0.152431, 0.152468, 0.152615, 0.152495, 0.152392, 0.152529, 0.152432, 0.152414, 0.152319, 0.152355, 0.152347, 0.152287, 0.152269, 0.152221, 0.152188, 0.152173, 0.152173, 0.152089, 0.152175, 0.152091, 0.152103, 0.152385, 0.15235, 0.151983, 0.152012, 0.151979, 0.152158, 0.152039, 0.152009, 0.152029]} |

### Hybrid fusion
`final = alpha * IF_norm + (1 - alpha) * AE_norm` with **alpha = 0.50**, beta = 0.50, hybrid threshold = **0.8680**.

Selection: alpha maximises f1 on the labelled validation split; thresholds flag the top 0.5% of validation scores (alert budget). Individual thresholds: IF = 0.7715, AE = 0.9770. Normalisation: log_sigmoid (fitted on train scores).

![autoencoder loss](ae_loss.png)

## 4. Evaluation on the test split
| model | precision | recall | F1 | FPR | ROC-AUC | PR-AUC | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | 0.0039 | 0.3243 | 0.0078 | 0.0048 | 0.9683 | 0.0142 | 12 | 3030 | 628811 | 25 |
| Autoencoder | 0.0034 | 0.1892 | 0.0067 | 0.0032 | 0.9279 | 0.0014 | 7 | 2043 | 629798 | 30 |
| Hybrid (IF + AE) | 0.0039 | 0.3784 | 0.0078 | 0.0056 | 0.9485 | 0.0260 | 14 | 3537 | 628304 | 23 |
| Isolation Forest (sklearn contamination rule) | 0.0003 | 1.0000 | 0.0006 | 0.1985 | 0.9683 | 0.0142 | 37 | 125420 | 506421 | 0 |

Thresholds for all three models were tuned on the validation split with the same procedure; the last row shows Isolation Forest's built-in contamination rule for reference.

**Conclusion:** on this dataset the hybrid model does not improve on the best single model (F1 0.0078 vs 0.0078, gain +0.0000).

![comparison](comparison.png)

![pr_curves](pr_curves.png)

![score_distributions](score_distributions.png)

![confusion_matrices](confusion_matrices.png)

## 5. Detection overview
![activity by hour](activity_by_hour.png)

Flagged 22885 of 4212518 records (0.543%).

## 6. Review level (unusual login hour)
Logins the model treats as normal but that happen at an hour the user almost never uses are put in a lower-severity **Review** list instead of raising an alert. Threshold: hour surprise >= 3.020 (calibrated so 1.00% of normal training logins would reach it). 36024 records (0.855%) are in Review.

On the test split Review holds 0 labelled-abnormal and 2901 normal logins; recall of hybrid alert + Review together is 0.3784 (hybrid alone 0.3784).
