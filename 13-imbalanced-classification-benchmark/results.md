# Imbalanced Classification Benchmark — Results

Both development splits selected weighted logistic regression. Recalibrating that model substantially improved probability estimates without raising AP or changing the primary review list. Weighting by itself was a poor route to calibrated probabilities in both datasets.

## 1. Data and locked partitions

| Dataset | Partition | Rows | Positive cases | Prevalence |
| --- | --- | --- | --- | --- |
| Simulation | fit | 8000 | 216 | 2.70% |
| Simulation | model selection | 1600 | 43 | 2.69% |
| Simulation | calibration | 1600 | 43 | 2.69% |
| Simulation | policy | 1600 | 43 | 2.69% |
| Fraud | fit | 137831 | 262 | 0.19% |
| Fraud | model selection | 41350 | 88 | 0.21% |
| Fraud | calibration | 27566 | 28 | 0.10% |
| Fraud | policy | 27566 | 43 | 0.16% |
| Simulation | holdout | 3200 | 87 | 2.72% |
| Fraud | holdout | 41350 | 52 | 0.13% |

The chronological fraud split uses the earliest observation for each exact input vector and removes 9,144 later duplicates. The calibration block contains only 28 frauds. The policy and holdout prevalence differ. Review volumes can shift even if the exact cutoff is retained.

## 2. Model selection and ranking

| Dataset | Family | Setting | Development-selection AP |
| --- | --- | --- | --- |
| Simulation | Logistic | C=0.1 | 0.2690 |
| Simulation | Logistic | C=1.0 | 0.2686 |
| Simulation | Weighted logistic | C=0.1 | 0.2718 |
| Simulation | Weighted logistic | C=1.0 | 0.2718 |
| Simulation | Weighted boosting | leaves=7 | 0.1774 |
| Simulation | Weighted boosting | leaves=15 | 0.1558 |
| Fraud | Logistic | C=0.1 | 0.7138 |
| Fraud | Logistic | C=1.0 | 0.6952 |
| Fraud | Weighted logistic | C=0.1 | 0.8123 |
| Fraud | Weighted logistic | C=1.0 | 0.8227 |
| Fraud | Weighted boosting | leaves=7 | 0.8119 |
| Fraud | Weighted boosting | leaves=15 | 0.7894 |

Weighted logistic won selection AP for both sources. On the fraud holdout boosting ranked higher, with 0.738 AP versus 0.696 for the frozen winner. This is a meaningful difference between two periods, not a post-hoc reason to pick boosting on the final test.

## 3. Held-out probabilities and decisions

| Source | Score | AP | Brier | Log loss | TP | FP | Review rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Simulation | Prior | 0.0272 | 0.02645 | 0.12483 | 0 | 0 | 0.00% |
| Simulation | Logistic | 0.2807 | 0.02264 | 0.09157 | 56 | 267 | 10.09% |
| Simulation | Weighted logistic | 0.2812 | 0.13720 | 0.42446 | 53 | 261 | 9.81% |
| Simulation | Weighted boosting | 0.2068 | 0.10090 | 0.31548 | 47 | 287 | 10.44% |
| Simulation | Weighted logistic + prior correction | 0.2812 | 0.02262 | 0.09179 | 53 | 261 | 9.81% |
| Simulation | Winner + sigmoid | 0.2812 | 0.02274 | 0.09234 | 53 | 261 | 9.81% |
| Fraud | Prior | 0.0013 | 0.00126 | 0.00978 | 0 | 0 | 0.00% |
| Fraud | Logistic | 0.5757 | 0.00084 | 0.00451 | 40 | 149 | 0.46% |
| Fraud | Weighted logistic | 0.6962 | 0.02817 | 0.11013 | 41 | 127 | 0.41% |
| Fraud | Weighted boosting | 0.7384 | 0.00752 | 0.03632 | 41 | 138 | 0.43% |
| Fraud | Weighted logistic + prior correction | 0.6962 | 0.00092 | 0.00632 | 41 | 127 | 0.41% |
| Fraud | Winner + sigmoid | 0.6962 | 0.00050 | 0.00344 | 41 | 127 | 0.41% |

In the simulation, class weighting barely changed AP compared with ordinary logistic regression. On fraud it raised AP from 0.576 to 0.696. The weighted scores were poorly scaled as probabilities on both datasets. Prior correction helped, and the independently fitted sigmoid further improved the fraud Brier score. The raw and calibrated winner retained the same decisions once each score scale had its own cutoff.

### Paired Brier score change

| Dataset | Resampling units | Mean reduction | 95% interval |
| --- | --- | --- | --- |
| Simulation | 3200 | 0.11445 | [0.10702, 0.12115] |
| Fraud | 7 | 0.02767 | [0.02675, 0.02896] |

The simulation resamples rows. Fraud resamples seven whole time blocks. These are paired checks on frozen models, with limited evidence about other fraud windows.

## 4. Review-budget sensitivity

| Dataset | Development budget | Holdout review rate | TP | FP | Recall | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Simulation | 5.00% | 4.84% | 36 | 119 | 41.38% | 23.23% |
| Simulation | 10.00% | 9.81% | 53 | 261 | 60.92% | 16.88% |
| Simulation | 20.00% | 19.72% | 67 | 564 | 77.01% | 10.62% |
| Fraud | 0.25% | 0.19% | 39 | 41 | 75.00% | 48.75% |
| Fraud | 0.50% | 0.41% | 41 | 127 | 78.85% | 24.40% |
| Fraud | 1.00% | 0.84% | 42 | 304 | 80.77% | 12.14% |

On fraud, doubling the main development budget from 0.50% to 1.00% caught **one additional fraud** and added **177** false alarms. The actual number of audits a team can do is an operational constraint, so those counts are more actionable than a cutoff value alone.

## 5. Error slices and verification

| Dataset | Fit-defined field | Holdout band | Rows | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- |
| Simulation | x0 | low | 1091 | 0 | 3 | 3 |
| Simulation | x0 | middle | 1065 | 0 | 24 | 11 |
| Simulation | x0 | high | 1044 | 53 | 234 | 20 |
| Fraud | Amount | low | 16259 | 24 | 74 | 5 |
| Fraud | Amount | middle | 13679 | 6 | 21 | 2 |
| Fraud | Amount | high | 11412 | 11 | 32 | 4 |

The notebook reviews 20 individual false alarms and misses using original row indexes and available features. Discrimination or payment behavior cannot be inferred from anonymous components. Both fitted estimators, sigmoid calibrators, and frozen cutoffs are exported locally. Reloading the bundles reproduces the held-out probabilities and flags. [Open the executed notebook](imbalanced_classification_benchmark.ipynb)
