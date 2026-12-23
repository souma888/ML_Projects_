# Regression Benchmark — Results

Ridge led both objective choices on the diabetes data. Extra Trees led both on the nonlinear simulation. The holdout averages conceal different errors at the extremes and uneven prediction-interval coverage.

## 1. Splits and model selection

| Dataset | Fitting rows | Calibration rows | Holdout rows | Missing on fit |
| --- | --- | --- | --- | --- |
| Diabetes | 261 | 79 | 102 | 0 |
| Simulation | 569 | 170 | 221 | 0 |

| Dataset | Objective | Model | Setting | Fold mean | Fold SD |
| --- | --- | --- | --- | --- | --- |
| Diabetes | MAE | Ridge | alpha=0.1 | 45.92 | 3.90 |
| Diabetes | RMSE | Ridge | alpha=10 | 55.76 | 3.69 |
| Simulation | MAE | ExtraTreesRegressor | min_samples_leaf=2 | 3.20 | 0.30 |
| Simulation | RMSE | ExtraTreesRegressor | min_samples_leaf=2 | 4.21 | 0.39 |

The reference models and learned regressors share four folds repeated twice. Scaling and imputation are fitted inside the folds. The table reports fold spread descriptively because the repeats reuse observations. Models were selected before interval calibration and test evaluation.

## 2. Held-out errors

| Dataset | Policy | Fitted family | MAE | RMSE | Median absolute error | R² |
| --- | --- | --- | --- | --- | --- | --- |
| Diabetes | Mean | DummyRegressor | 64.12 | 73.93 | 63.28 | -0.008 |
| Diabetes | Median | DummyRegressor | 62.94 | 73.76 | 56.50 | -0.004 |
| Diabetes | MAE | Ridge | 39.96 | 50.90 | 31.18 | 0.522 |
| Diabetes | RMSE | Ridge | 40.01 | 50.85 | 31.37 | 0.523 |
| Simulation | Mean | DummyRegressor | 5.96 | 7.86 | 4.25 | -0.040 |
| Simulation | Median | DummyRegressor | 5.99 | 7.91 | 4.38 | -0.052 |
| Simulation | MAE | ExtraTreesRegressor | 3.28 | 4.51 | 2.32 | 0.657 |
| Simulation | RMSE | ExtraTreesRegressor | 3.28 | 4.51 | 2.32 | 0.657 |

Changing the objective moved the diabetes Ridge setting and only slightly changed the final losses. The two objectives picked the same Extra Trees configuration on the simulation. The paired RMSE intervals below resample the same held-out observations for the selected model and the fitting mean.

| Dataset | RMSE improvement interval vs. mean | Nominal coverage | Observed coverage | Interval width |
| --- | --- | --- | --- | --- |
| Diabetes | [15.73, 30.04] | 90% | 98.0% | 207.51 |
| Simulation | [2.82, 3.88] | 90% | 90.0% | 15.44 |

The diabetes intervals were wide and covered 98.0% on this split. The simulation averaged approximately the nominal level, with different coverage by noise regime.

## 3. Slices, cases, and feature sensitivity

| Dataset | Slice definition | Slice | Rows | MAE | Mean residual | Coverage |
| --- | --- | --- | --- | --- | --- | --- |
| Diabetes | Actual target | low | 43 | 34.84 | -29.21 | 97.7% |
| Diabetes | Actual target | middle | 28 | 26.50 | 0.61 | 100.0% |
| Diabetes | Actual target | high | 31 | 59.38 | 55.85 | 96.8% |
| Simulation | Actual target | low | 55 | 4.06 | -3.97 | 83.6% |
| Simulation | Actual target | middle | 72 | 1.69 | -0.43 | 100.0% |
| Simulation | Actual target | high | 94 | 4.05 | 3.46 | 86.2% |
| Simulation | Generator noise | high | 127 | 3.89 | 0.99 | 87.4% |
| Simulation | Generator noise | low | 94 | 2.46 | -0.52 | 93.6% |

Residual is actual minus predicted. The diabetes model overpredicted the low target band and underpredicted the high band. On the synthetic generator, high-noise rows had worse MAE and lower coverage. Slices based on observed targets describe where evaluation errors collect. These bands are not available at prediction time.

The notebook lists 20 high-error rows from both holdouts. It also reports the change in RMSE when each input is shuffled. For example, shuffling `s5` increased diabetes RMSE by 12.74 points on average. This measures model reliance under shuffling and cannot identify a causal effect.

## 4. Training-target corruption

| Model | Clean RMSE | Mean RMSE change | Trial range |
| --- | --- | --- | --- |
| OLS | 7.086 | 0.022 | [-0.047, 0.091] |
| Huber | 7.132 | 0.004 | [-0.042, 0.051] |

Both models saw the same 16 corruption draws and the same untouched holdout. Huber's mean deterioration was smaller, with overlapping trial ranges. OLS had slightly lower clean RMSE. These comparisons illustrate the difference between sensitivity to a perturbation and absolute predictive quality under one nonlinear generator.

## 5. Reproducibility

Both bundles include the fitted pipeline, ordered inputs, and the calibrated radius. Reload checks reproduce the original point predictions. The tests check loss definitions, finite-sample conformal rank, invalid inputs, and paired bootstrap behavior. The diabetes dataset is used for statistical benchmarking. [Open the executed notebook](regression_benchmark.ipynb)
