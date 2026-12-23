# Explainability and Fairness Study — Results

The model without recorded gender reached **0.651 AP**. Restoring gender and refitting the same random-forest specification changed AP to **0.648**. At the main operating point, the recall gap was **-1.6 pp** for the primary policy, with a profile-bootstrap interval of [-11.2 pp, +7.7 pp]. The paired change in the recall gap was **+1.5 pp** [-1.5 pp, +4.6 pp]. These intervals leave meaningful uncertainty about the direction of the gap and the effect of restoring the field.

## 1. Audit and selection

The fixed split used 4,227 fitting rows, 1,402 policy rows, and 1,414 holdout rows. The fit partition had 5 missing `TotalCharges` cells, 39 rows beyond the first copy of their exact profile, and 14 profiles with both target labels. I kept those rows together. Tenure and total charges had a Spearman correlation of 0.887, which motivates the joint-shuffle comparison. The strongest measured categorical difference by recorded gender was InternetService at 1.9% total variation. That diagnostic covers marginal distributions in this split.

The grouped outer folds gave mean AP of 0.668 for the full search, 0.661 for untuned logistic regression, and 0.266 for the prior. The final fit search selected a 90-tree random forest with minimum leaf size 15.

| Family | Best mean fit CV AP | Fold SD |
| --- | --- | --- |
| RandomForestClassifier | 0.662 | 0.014 |
| LogisticRegression | 0.655 | 0.020 |
| HistGradientBoostingClassifier | 0.649 | 0.016 |

## 2. Locked performance and review policy

| Model or policy | AP | ROC AUC | Brier | Review rate | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| Excluded | 0.651 | 0.825 | 0.144 | 26.4% | 59.8% | 57.9% |
| Included | 0.648 | 0.824 | 0.144 | 25.5% | 61.5% | 57.7% |
| Untuned logistic | 0.625 | 0.825 | 0.145 | — | — | — |
| Prior | 0.272 | 0.500 | 0.198 | — | — | — |

Both models were allowed to flag up to 25% on the separate policy partition. The resulting holdout rates were 26.4% and 25.5%. A fixed cutoff can yield more alerts on a new batch. The notebook shows ROC, precision–recall and reliability curves, with the primary confusion matrix at the frozen cutoff.

## 3. How group comparisons depend on the operating point

| Gender feature | Recorded group | Rows | Observed churn | Alerts | Recall (95% Wilson) | FPR (95% Wilson) |
| --- | --- | --- | --- | --- | --- | --- |
| Excluded | Female | 688 | 177 | 179 | 57.1% [49.7%, 64.1%] | 15.3% [12.4%, 18.6%] |
| Excluded | Male | 726 | 208 | 194 | 58.7% [51.9%, 65.1%] | 13.9% [11.2%, 17.1%] |
| Included | Female | 688 | 177 | 176 | 57.6% [50.3%, 64.7%] | 14.5% [11.7%, 17.8%] |
| Included | Male | 726 | 208 | 185 | 57.7% [50.9%, 64.2%] | 12.5% [10.0%, 15.7%] |

The primary policy caught 101 of 177 observed churners in the Female group and 122 of 208 in the Male group. The comparison also counts unnecessary reviews among customers who stayed. A policy can narrow a recall gap while widening a false-positive gap.

| Gap (Female − Male) | Policy | Difference | 95% paired profile-bootstrap interval |
| --- | --- | --- | --- |
| selection_rate | Excluded | -0.7 pp | [-5.2 pp, +3.4 pp] |
| selection_rate | Included | +0.1 pp | [-4.3 pp, +4.3 pp] |
| selection_rate | Included minus excluded gap | +0.8 pp | [-0.9 pp, +2.4 pp] |
| TPR | Excluded | -1.6 pp | [-11.2 pp, +7.7 pp] |
| TPR | Included | -0.1 pp | [-9.8 pp, +9.6 pp] |
| TPR | Included minus excluded gap | +1.5 pp | [-1.5 pp, +4.6 pp] |
| FPR | Excluded | +1.4 pp | [-3.0 pp, +5.5 pp] |
| FPR | Included | +1.9 pp | [-2.1 pp, +6.0 pp] |
| FPR | Included minus excluded gap | +0.6 pp | [-1.3 pp, +2.5 pp] |

These intervals resample profiles and keep both policies paired on every draw. They describe holdout sampling variability for two frozen fits. The uncertainty includes zero for each displayed policy difference. It does not establish equal errors, absence of proxies, or equivalence between policies.

| Gender feature | Development budget | Holdout review rate | Recall gap | FPR gap |
| --- | --- | --- | --- | --- |
| Excluded | 15.0% | 15.6% | -2.8 pp | -1.1 pp |
| Excluded | 25.0% | 26.4% | -1.6 pp | +1.4 pp |
| Excluded | 35.0% | 36.5% | -2.5 pp | -1.8 pp |
| Included | 15.0% | 16.3% | -4.3 pp | -0.9 pp |
| Included | 25.0% | 25.5% | -0.1 pp | +1.9 pp |
| Included | 35.0% | 37.0% | -5.7 pp | -0.4 pp |

For the primary policy, the false-positive gap changed sign between the 15%, 25%, and 35% development budgets. A single threshold is therefore a poor summary of how the two cohorts compare.

### Recorded gender × senior-citizen indicator

| Recorded intersection | Rows | Observed churn | Recall (95% Wilson) | FPR (95% Wilson) |
| --- | --- | --- | --- | --- |
| Female / non-senior | 581 | 135 | 57.8% [49.3%, 65.8%] | 13.2% [10.4%, 16.7%] |
| Female / senior | 107 | 42 | 54.8% [39.9%, 68.8%] | 29.2% [19.6%, 41.2%] |
| Male / non-senior | 606 | 160 | 55.6% [47.9%, 63.1%] | 11.9% [9.2%, 15.2%] |
| Male / senior | 120 | 48 | 68.8% [54.7%, 80.1%] | 26.4% [17.6%, 37.6%] |

The two senior cells had 42 and 48 positive labels, which limits the precision of the recall comparison. The primary policy's observed FPR was higher in both senior cells than their non-senior counterparts. These are descriptive slices of one fictional sample. The model itself received the senior-citizen indicator.

## 4. What the explanations say

- **Exact linear SHAP.** Tenure led the fitted logistic comparator. Its mean absolute contribution moved from 1.204 to 1.449 log-odds units when I changed references from all training rows to customers with at least 24 months of tenure. Both explanations reconstruct exactly the same logistic scores. The reference logit moved from -1.712 to -2.692.
- **Estimated Shapley values for the random forest.** Contract led at 0.077 mean absolute probability contribution. Both 48-path seeds agreed on 5 of the top five fields. The mean absolute per-case, per-field difference was 0.0036 across the same 40 diagnostic rows. Additivity is checked for every row, but by itself cannot establish that finite-path estimates have converged or apply to another background.
- **Permutation importance.** Shuffling Contract reduced AP by 0.076 on average. The joint tenure and total-charges shuffle reduced AP by 0.143, compared with 0.069 and 0.043 when shuffling each on its own. A joint shuffle breaks some relationships while retaining the within-pair association. Comparing these drops shows sensitivity to the perturbation and does not identify causal effects.

## 5. Individual error review

The notebook lists 20 extreme errors, five false alarms and five misses in each recorded gender group. For example, the model assigned row 2927 a score of 0.841 at one month of tenure on a month-to-month contract. The customer stayed. At row 268 it assigned 0.002 to a 59-month customer on a two-year contract who churned. These examples illustrate why common risk patterns cannot decide every individual case. The dataset cannot establish why either customer left or stayed.

For those two cases, the local Shapley paths start at a mean reference probability of **0.258**. On row 2927, tenure contributed **+0.137** and total charges contributed **+0.106** to the score relative to that reference. On row 268, contract contributed **−0.076** and tenure **−0.037**. The full contributions sum to the corresponding model scores after adding the reference. These are model explanations under the specified background.

## 6. Reproducibility and limits

Both fitted pipelines, ordered input names, and frozen cutoffs are exported to the local artifacts folder. The notebook verifies scores and flags after reload. The [offline tests](test_audit.py) exercise the split guards, cutoff ties, group rate denominators, and explanation mathematics. The [data dictionary](data_dictionary.md) records the original fields, exclusions and source.

This is a fictional snapshot without dated feature history. It cannot establish future or causal effects, infer the value of retention outreach, or generalize the recorded categories to all gender or protected groups. The same source was used in the earlier version of this study. Independent replication needs a new, suitably timestamped sample.

[Open the executed notebook](explainability_fairness_study.ipynb) for fold scores, diagnostic plots, and case-level output.
