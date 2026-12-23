# Spam benchmark results

The tighter cutoff cut false alarms from **32 to 11** on the holdout. It also let 30 more spam emails through. I chose that cutoff using validation data, where it flagged 2.00% of legitimate mail. On the holdout, the rate was 2.08%.

The holdout had 530 legitimate emails and 378 spam emails. Across the training folds, histogram gradient boosting scored 0.9776 average precision, logistic regression scored 0.9223, and the prior baseline scored 0.3904.

| Holdout configuration | Precision | Recall | F1 | Average precision | ROC AUC | False alarms | Missed spam |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior baseline at 0.50 | 0.0000 | 0.0000 | 0.0000 | 0.4163 | 0.5000 | 0 | 378 |
| Boosting at 0.50 | 0.9177 | 0.9444 | 0.9309 | 0.9720 | 0.9810 | 32 | 21 |
| Boosting at the tuned cutoff | 0.9675 | 0.8651 | 0.9134 | 0.9720 | 0.9810 | 11 | 51 |
| Boosting with all features at its tuned cutoff | 0.9704 | 0.8677 | 0.9162 | 0.9743 | 0.9839 | 10 | 50 |

Adding back the two source-specific features produced one fewer false alarm and one fewer miss at the tuned operating point. I kept the filtered version as the main model because those signals might work differently in another mailbox.

Three of the four legitimate emails flagged closest to the cutoff contained dollar signs in their feature counts. The four lowest-scored misses all had a zero dollar-sign frequency. I can see the feature patterns, but the dataset has no raw text to tell me what those messages said.

The experiment used scikit-learn 1.7.2, group-aware splits with seed 42, and protected matching feature vectors from crossing splits. The exported pipeline and cutoff reproduced the held-out scores after reload.
