# Leakage-Resistant Model Selection — Results

The most convincing failures were supervised feature selection on all rows and giving a temporal model a field created after prediction. Grouping identical rows also changed both public benchmarks. The size of the apparent improvement depended on which rows were scored.

## 1. Who appears on both sides of the split?

| Dataset | Dev rows | Profiles | Extra repeat rows | Conflicting profiles |
| --- | --- | --- | --- | --- |
| White wine | 3902 | 3168 | 734 | 0 |
| Spambase | 3693 | 3340 | 353 | 3 |

| Dataset | Split | Mean fold metric | Mean validation rows seen in training | Shared profiles per fold |
| --- | --- | --- | --- | --- |
| White wine | row CV | 0.395 | 26.9% | 230–258 |
| White wine | group CV | 0.547 | 0.0% | 0–0 |
| Spambase | row CV | 0.974 | 11.6% | 57–65 |
| Spambase | group CV | 0.973 | 0.0% | 0–0 |

Wine uses MAE, where lower is better. Spam uses average precision (AP), where higher is better. These are fold means with a fixed estimator. The row-wise and grouped validation sets differ in composition, and spam AP moves with prevalence. The notebook records the target mean and fold sizes so the full gap can be inspected without attributing all of it to leakage.

### Distribution checks on development data

| Development data | Missing cells | Zero-IQR inputs | Strongest pair (Pearson r) | Largest IQR tail among eligible inputs |
| --- | --- | --- | --- | --- |
| White wine | 0 | 0 | residual sugar and density (0.842) | citric acid (5.6%) |
| Spambase | 0 | 41 | word_freq_857 and word_freq_415 (0.994) | word_freq_re (21.3%) |

The wine inputs had positive IQRs across all columns. Spambase had 41 zero-IQR inputs, which reflects how sparse many of its frequency features are. The notebook excludes those columns from the IQR-tail calculation and retains the rows. Residual sugar and density moved together for wine. Some telephone-number tokens were nearly redundant for spam. That context matters when interpreting a single-column permutation.

## 2. What changes when matching rows are deliberately exposed?

| Dataset | Scored slice | Clean | Contaminated | Average apparent gain | Range across four trials |
| --- | --- | --- | --- | --- | --- |
| White wine | all | 0.551 | 0.423 | +0.128 | +0.103 to +0.150 |
| White wine | matched | 0.569 | 0.000 | +0.569 | +0.487 to +0.677 |
| White wine | unmatched | 0.545 | 0.544 | +0.001 | -0.001 to +0.003 |
| Spambase | all | 0.970 | 0.976 | +0.006 | -0.002 to +0.012 |
| Spambase | matched | 0.977 | 0.992 | +0.015 | -0.031 to +0.045 |
| Spambase | unmatched | 0.971 | 0.974 | +0.002 | +0.001 to +0.005 |

A positive gain means lower MAE for wine or higher AP for spam. In the matched wine slice, the contaminated forest reproduced the same quality score for every repeated profile it saw, lowering mean MAE from 0.569 to 0.000. The near-zero change on unmatched wine rows helps locate the gain. For spam, the much smaller and more variable change shows why a profile overlap count is a useful diagnostic even when the headline metric barely moves. Both versions predict identical rows and have the same training row count and target histogram. Matching companion rows were reserved from validation and never scored. The unmatched slice shows how much swapping training rows changed the rest of the evaluation. These repeated splits share data, so the range describes the runs and is not a confidence interval. The companion swap measures a specific duplicate mechanism and is not an estimate of each dataset’s overall contamination rate.

## 3. Can supervised preprocessing invent signal?

Across 12 independently generated random-label datasets, global supervised feature selection produced mean balanced accuracy 0.735 versus 0.497 for fold-local selection. The paired mean difference was +0.238 with a bootstrap interval of [+0.221, +0.255]. The generator contains no label signal. The fold-local result is the expected near-chance reference for this setup. The figure in the notebook shows all the replications.

## 4. Does a chronological split enforce what was known?

| Protocol | Training rows | Same future test rows | Future AP |
| --- | --- | --- | --- |
| valid as-of | 2513 | 1464 | 0.529 |
| invalid immature labels | 2849 | 1464 | 0.528 |
| invalid late review | 2513 | 1464 | 0.873 |

At the cutoff, 336 otherwise historical rows had outcomes that were still unavailable. Adding those labels changed future AP by -0.001. It also changed how much recent training data was available, so the difference is not a pure feature ablation. The post-outcome review flag changed AP by +0.344. Both are invalid at week 17 even if a particular rerun shows little benefit. Returning and new customers are scored separately in the notebook to distinguish chronology from customer overlap.

## 5. Which score estimates the tuning procedure?

| Dataset | Mean best inner | Mean outer | Outer fold SD | Inner apparent advantage | Mean outer baseline |
| --- | --- | --- | --- | --- | --- |
| White wine | 0.552 | 0.547 | 0.015 | -0.005 | 0.626 |
| Spambase | 0.971 | 0.975 | 0.004 | -0.004 | 0.389 |

The inner score was used to choose a model and setting. The outer score comes from groups excluded from that choice. I orient the advantage so a positive value means the inner score looked better. These folds differ in training size, target mix, and profile mix, so the signed gap is descriptive. Outer SD describes variation across folds. It is not a confidence interval.

### Search size on random labels

Each replicate fits candidates on one block, ranks them on a second block, and tests the same winner on a third. Signal is absent by construction and candidate budgets share the same ordered pool.

| Candidates searched | Mean selected validation accuracy | Mean independent test accuracy | Validation advantage |
| --- | --- | --- | --- |
| 1 | 0.508 | 0.488 | +0.020 |
| 8 | 0.569 | 0.495 | +0.073 |
| 32 | 0.597 | 0.499 | +0.098 |
| 128 | 0.632 | 0.495 | +0.137 |

The 128-candidate search reported 63.2% validation accuracy, while the selected models averaged 49.5% on independent tests. The extra advantage over searching one candidate was +0.117 with a paired bootstrap interval of [+0.095, +0.140]. The public benchmarks did not show a positive mean inner-to-outer gap. The controlled experiment shows how the gap can emerge as the search gets larger when the underlying signal is absent.

## 6. What held up on the locked groups?

| Dataset | Rows / profiles | Winner | Model | Baseline | Paired gain (95% interval) |
| --- | --- | --- | --- | --- | --- |
| White wine | 996 / 793 | ExtraTreesRegressor (min_samples_leaf=1) | 0.538 MAE | 0.649 | +0.111 [+0.070, +0.154] |
| Spambase | 908 / 840 | ExtraTreesClassifier (min_samples_leaf=1) | 0.970 AP | 0.416 | +0.553 [+0.516, +0.588] |

### Does the ensemble improve on a simple trained model?

| Dataset | Locked test rows | Selected ensemble | Standalone linear | Dummy |
| --- | --- | --- | --- | --- |
| White wine | 996 | 0.538 MAE | 0.578 | 0.649 |
| Spambase | 908 | 0.970 AP | 0.922 | 0.416 |

The same outer folds gave Ridge an average MAE of 0.590 and logistic regression an average AP of 0.931. The selected ensembles had an advantage on both the grouped outer estimates and the locked split. The candidate grid was fixed to ten settings per dataset across a linear model, a single decision tree, and Extra Trees.

Each pipeline was selected and fit on development groups only. A positive gain means the selected pipeline beat its training-only baseline. The intervals resample whole holdout profiles and compare paired predictions, conditional on the fitted models. Wine holdout RMSE was 0.700. The wine slices break down signed error by actual rating. The spam slices show counts, AP and prevalence for repeated and singleton profiles, because their raw APs depend on class balance as well as model ranking.

### Holdout error slices

A positive wine residual means the model predicted a higher score than the recorded rating.

| Wine rating | Rows | Mean signed error | MAE |
| --- | --- | --- | --- |
| ≤5 | 360 | +0.570 | 0.586 |
| 6 | 428 | -0.079 | 0.381 |
| ≥7 | 208 | -0.764 | 0.777 |

| Spam profile slice | Rows | Spam emails | Spam prevalence | AP |
| --- | --- | --- | --- | --- |
| singleton | 805 | 327 | 40.6% | 0.967 |
| repeated profile | 103 | 51 | 49.5% | 0.982 |

The nearest-development distance check found median standardized distances of 0.315 for wine and 0.259 for spam. A short nonzero distance is a warning about possible dependence, not proof that the rows share an entity. Real deployment would need producer or sender IDs, acquisition times, and point-in-time availability information to validate the corresponding split policy. The simulations are controls for specific failure mechanisms. Real effect sizes will depend on the data and the search.

### Spam at the development-picked cutoff

The 0.667 cutoff reached 1.8% false positives and 86.8% recall on grouped out-of-fold development scores. On the holdout it caught **326 of 378** spam emails and flagged **11 of 530** legitimate emails. Precision was 96.7%, recall 86.2%, and false-positive rate 2.08%. ROC AUC was 0.980 and Brier score 0.048. The holdout FPR slightly exceeded the 2% development budget. The notebook shows PR, ROC and calibration curves plus the confusion matrix.

### Individual cases and feature sensitivity

The notebook lists all 20 reviewed error cases, with source-row numbers and nearest development-profile distances. All five selected wine overpredictions were wines rated 3. Row 445 was predicted at 5.93. Row 3489 had the largest underprediction, at 4.96 for a wine rated 8. These errors show where predictions compress toward more common ratings. In spam, two legitimate rows (2137 and 2917) received scores of 1.000, and two spam rows (351 and 364) received 0.000. Those displayed feature values alone cannot explain the decisions. The model uses the full admitted feature vector and the raw message text is unavailable.

The largest mean shuffle effects were `alcohol` for wine (MAE increased 0.155 points) and `word_freq_remove` for spam (AP dropped 0.025). These describe reliance in the fitted model. Correlation and the shuffled distribution limit causal interpretation.

### Repeatability and limits

The notebook exports both fitted pipelines with ordered input names and the applicable cutoff. A round-trip check recreates held-out scores and spam flags. The [test suite](test_evaluation.py) exercises group overlap, point-in-time feature and label guards, deterministic splits, preprocessing shape and finite outputs, and artifact reloads. These locked partitions were reported in the prior version and are retained for comparability. A new external dataset would be needed for independent replication across versions.

[Open the executed notebook](leakage_resistant_model_selection.ipynb) for code, fold tables, diagnostics and plots.
