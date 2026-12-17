# Model evaluation report: `v20261217-051105-a80b`

Created 2026-12-17T05:11:49.174509+00:00 from dataset #3 (3318984 login records, 883763 users, labels: yes).

> Scores indicate **behavioural abnormality**, not confirmed malicious activity.

Trained models: **Hybrid (Isolation Forest + Autoencoder with score fusion)**.

## 1. Data split (leakage-free)
Strategy: **chronological**. Preprocessing, Isolation Forest, the Autoencoder and the score normalisers are fitted on *train* only; fusion weight and thresholds are chosen on *validation*; all models are compared on *test*.

| split | records | from | to |
|---|---|---|---|
| train | 2323288 | 2020-02-03T12:44:12 | 2020-09-01T10:12:44 |
| validation | 497848 | 2020-09-01T10:12:45 | 2020-10-16T11:49:22 |
| test | 497848 | 2020-10-16T11:49:23 | 2020-11-30T23:59:50 |

Autoencoder training rows (normal only when labelled): 2323185.

## 2. Contextual features
Numeric: `country_new`, `location_change_speed`, `country_global_rarity`, `device_global_rarity`

Categorical (one-hot): none

Model input dimension: 4. Users with fewer than 1 prior logins have baseline-dependent features neutralised (handled separately, not auto-flagged).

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
| device_choice | auto: CPU (no GPU visible to TensorFlow; 118 weights) |
| architecture | 4 -> 8 -> 2 -> 8 -> 4 |
| activation | relu |
| output_activation | linear |
| dropout | 0.0000 |
| l2 | 0.0000 |
| optimizer | Adam(lr=0.001) |
| loss | mean squared error |
| batch_size | 256 |
| max_epochs | 60 |
| epochs_run | 45 |
| early_stopping_patience | 6 |
| final_train_loss | 0.0194 |
| final_val_loss | 0.0184 |
| parameters | 118 |
| trained_on_normal_only | True |
| score | mean squared reconstruction error per record, each feature divided by its mean training error |
| error_weighting | standardized |
| input_noise_std | 0.0000 |
| loss_history | {'loss': [0.057179, 0.037309, 0.037012, 0.036823, 0.035789, 0.026429, 0.022848, 0.022493, 0.022293, 0.022191, 0.021919, 0.02176, 0.021626, 0.021522, 0.021212, 0.020845, 0.020619, 0.020443, 0.020259, 0.020105, 0.019995, 0.01987, 0.019782, 0.01972, 0.019673, 0.019685, 0.019676, 0.019631, 0.019615, 0.019599, 0.019562, 0.019548, 0.019593, 0.019583, 0.0195, 0.019526, 0.019461, 0.019512, 0.019561, 0.01945, 0.019424, 0.019447, 0.019453, 0.019473, 0.019418], 'val_loss': [0.034527, 0.033846, 0.034018, 0.034195, 0.031969, 0.02209, 0.021768, 0.021233, 0.021167, 0.02102, 0.020685, 0.020806, 0.020611, 0.020519, 0.020115, 0.019656, 0.019081, 0.019326, 0.019365, 0.019208, 0.019164, 0.019208, 0.019054, 0.019017, 0.01904, 0.01906, 0.019059, 0.019133, 0.018804, 0.018839, 0.01889, 0.018872, 0.018464, 0.018401, 0.018811, 0.018678, 0.018697, 0.018662, 0.01828, 0.018638, 0.018796, 0.018529, 0.018428, 0.018429, 0.018413]} |

### Hybrid fusion
`final = alpha * IF_norm + (1 - alpha) * AE_norm` with **alpha = 0.50**, beta = 0.50, hybrid threshold = **0.9462**.

Selection: alpha maximises f1 on the labelled validation split; thresholds flag the top 0.5% of validation scores (alert budget). Individual thresholds: IF = 0.8924, AE = 1.0000. Normalisation: log_sigmoid (fitted on train scores).

### Hyperparameter search (validation split)
Objective: validation roc_auc on 497,848 labelled rows (25 abnormal); 186.1 s. Candidates fitted on the training split and scored on labelled validation rows; the test split was not used. The autoencoder winner is retrained with the full epoch budget.

| n_estimators | max_samples | max_features | roc_auc |
|---|---|---|---|
| 100 | auto | 1.0000 | 0.9482 |
| 100 | auto | 0.5000 | 0.9435 |
| 100 | 1024 | 1.0000 | 0.9474 |
| 100 | 1024 | 0.5000 | 0.9324 |
| 300 | auto | 1.0000 | 0.9557 |
| 300 | auto | 0.5000 | 0.9484 |
| 300 | 1024 | 1.0000 | 0.9519 |
| 300 | 1024 | 0.5000 | 0.9333 |

| autoencoder layers | input noise | roc_auc | epochs run |
|---|---|---|---|
| 8 → 2 | 0.0000 | 0.9227 | 30 |
| 8 → 2 | 0.1000 | 0.8886 | 30 |
| 8 → 3 | 0.0000 | 0.8725 | 30 |
| 8 → 3 | 0.1000 | 0.9082 | 30 |
| 16 → 8 → 2 | 0.0000 | 0.8423 | 30 |
| 16 → 8 → 2 | 0.1000 | 0.8152 | 30 |

Chosen: isolation forest {'n_estimators': 300, 'max_samples': 'auto', 'max_features': 1.0}; autoencoder {'architecture': [8, 2], 'noise_std': 0.0}. A better validation ranking does not guarantee a better test F1; compare with an untuned run.

![alpha search](alpha_search.png)

![autoencoder loss](ae_loss.png)

## 4. Evaluation on the test split
| model | precision | recall | F1 | FPR | ROC-AUC | PR-AUC | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | 0.0024 | 0.4615 | 0.0047 | 0.0051 | 0.9814 | 0.0034 | 6 | 2538 | 495297 | 7 |
| Autoencoder | 0.0025 | 0.4615 | 0.0051 | 0.0047 | 0.9752 | 0.0018 | 6 | 2354 | 495481 | 7 |
| Hybrid (IF + AE) | 0.0024 | 0.4615 | 0.0047 | 0.0051 | 0.9830 | 0.0035 | 6 | 2539 | 495296 | 7 |
| Isolation Forest (sklearn contamination rule) | 0.0003 | 0.9231 | 0.0006 | 0.0858 | 0.9814 | 0.0034 | 12 | 42725 | 455110 | 1 |

Thresholds for all three models were tuned on the validation split with the same procedure; the last row shows Isolation Forest's built-in contamination rule for reference.

**Conclusion:** on this dataset the hybrid model does not improve on the best single model (F1 0.0047 vs 0.0051, gain -0.0004).

![comparison](comparison.png)

![pr_curves](pr_curves.png)

![score_distributions](score_distributions.png)

![confusion_matrices](confusion_matrices.png)

## 5. Detection overview
![activity by hour](activity_by_hour.png)

Flagged 18103 of 3318984 records (0.545%).

## 6. Review level (unusual login hour)
Logins the model treats as normal but that happen at an hour the user almost never uses are put in a lower-severity **Review** list instead of raising an alert. Threshold: hour surprise >= 4.787 (calibrated so 1.00% of normal training logins would reach it). 24894 records (0.75%) are in Review.

On the test split Review holds 0 labelled-abnormal and 4419 normal logins; recall of hybrid alert + Review together is 0.4615 (hybrid alone 0.4615).
