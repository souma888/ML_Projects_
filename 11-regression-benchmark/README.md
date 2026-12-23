# Regression Benchmark

**Which model should you pick if typical errors and large errors matter differently?** I compare linear models, regularization, robust loss, and tree-based models on bundled diabetes data and a controlled nonlinear simulation.

[Executed notebook](regression_benchmark.ipynb) · [Results](results.md) · [Data dictionary](data_dictionary.md) · [Tests](test_regression_metrics.py)

## Method

1. Freeze independent fitting, interval-calibration, and held-out evaluation splits. Audit raw inputs and fit preprocessing only on training folds.
2. Compare mean and median references, OLS, Ridge, Lasso, Huber, a decision tree, and Extra Trees across eight shared validation folds. Select separately by MAE and RMSE.
3. Evaluate frozen models and paired bootstrap gains on the same holdout. Examine signed residuals, individual errors, and permutation importance.
4. Fit split-conformal prediction intervals on separate calibration residuals and compare coverage across target bands and known noise regimes. Stress-test OLS and Huber under paired training-label corruption.

## Findings

| Check | Held-out result |
| --- | --- |
| Diabetes | RMSE-selected Ridge scored **50.85 RMSE**, versus **73.93** for the fitting mean. |
| Synthetic nonlinear task | Extra Trees scored **4.51 RMSE**, versus **7.86** for the fitting mean. |
| Prediction intervals | Simulation coverage was **90.0% overall**, **87.4%** in the high-noise region and **93.6%** in the low-noise region. |
| Where the errors concentrate | On diabetes, the model underpredicted the upper target band by **55.85 points on average**. |

![Held-out residuals against predictions and interval coverage by target band.](figures/residuals_and_coverage.png)

## Limitations

The diabetes benchmark is small and has an educational scope. The fitted models are unsuitable for clinical decisions. The simulation has a known generator and does not represent deployment. Split-conformal intervals target marginal coverage under exchangeability. Conditional coverage depends on the subgroup and may differ from the nominal level.

## Run

From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m jupyterlab
```

The notebook runs offline and saves fitted models, intervals and metrics under `artifacts/`. Run the tests with:

```powershell
python -m pip install -r 11-regression-benchmark/requirements-test.txt
python -m pytest 11-regression-benchmark/test_regression_metrics.py -q
```
