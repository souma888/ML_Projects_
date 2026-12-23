# AutoML Pipeline — Results

Expanding the search from four to nine candidates improved neither holdout in this run. On wine, a simple untuned model beat the selected SVM. On the grouped fixture, the tighter holdout protocol mattered more than the search budget.

## 1. Fit data audit

| Dataset | Development rows | Features | Missing fitting cells | Repeated fitting profiles |
| --- | --- | --- | --- | --- |
| Wine | 137 | 13 | 0 | 0 |
| Grouped campaigns | 432 | 3 | 19 | 0 |

Groups were supplied only for the synthetic campaign fixture. No campaign group crossed the holdout. Median imputation and one-hot encoding are fitted within each classifier's fold, so validation rows cannot contribute their statistics or category levels.

## 2. Comparing search procedures

| Dataset | Budget | Candidates | Winner | Best final CV | Nested mean ± SD | Holdout macro F1 | Majority | Untuned logistic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Wine | quick | 4 | RBF SVM | 0.992 | 0.985 ± 0.013 | 0.974 | 0.187 | 1.000 |
| Wine | standard | 9 | RBF SVM | 0.992 | 0.978 ± 0.021 | 0.974 | 0.187 | 1.000 |
| Grouped campaigns | quick | 4 | logistic | 0.432 | 0.426 ± 0.093 | 0.436 | 0.201 | 0.436 |
| Grouped campaigns | standard | 9 | logistic | 0.437 | 0.421 ± 0.100 | 0.427 | 0.201 | 0.436 |

The 4- and 9-candidate budgets use paired holdouts and the same outer partitions. The inner search ranks configurations. The outer fold estimates performance of selecting a configuration. The final score belongs to the fitted winner and the fixed holdout. The difference between the final CV and the outer estimate also reflects different fitting sizes and composition.

The standard-budget policy was chosen for export before observing the holdout. On wine its one wrong prediction mattered because there are only 41 evaluation rows. The campaign fixture is deliberately harder, with a group-level effect unobserved by the admitted features. Treat these as small illustrative benchmarks.

## 3. Campaign ID shortcut

| Split | Fold | Shared campaigns | Macro F1 |
| --- | --- | --- | --- |
| row folds | 1 | 54 | 0.566 |
| row folds | 2 | 50 | 0.564 |
| row folds | 3 | 51 | 0.535 |
| group folds | 1 | 0 | 0.439 |
| group folds | 2 | 0 | 0.374 |
| group folds | 3 | 0 | 0.474 |

With the campaign code exposed, average macro F1 was **0.555** in stratified row folds and **0.429** with whole campaigns held together. Grouping removes the opportunity to reuse learned coefficients for a previously seen campaign. A different deployment target might intentionally score future observations from known groups, which would call for a different protocol.

## 4. Individual errors and CLI artifacts

The notebook shows the wine error and ten campaign errors, alongside class precision and recall. Standard-budget bundles include the fitted preprocessing and ordered columns. The CLI also writes candidate scores, nested folds, class metrics, and held-out summary JSON. Reload checks reproduce the original predictions.

[Open the notebook](automl_pipeline.ipynb)
