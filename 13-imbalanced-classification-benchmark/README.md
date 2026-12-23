# Imbalanced Classification Benchmark

What changes when you weight rare positives, recalibrate the scores, or adjust the review budget? I test those choices on a seeded rare-event simulation and the anonymized [ULB credit-card fraud sample](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

[Executed notebook](imbalanced_classification_benchmark.ipynb) · [Results](results.md) · [Data dictionary](data_dictionary.md) · [Tests](test_benchmark.py)

## Method

- Keep fitting, model selection, calibration, threshold policy, and final evaluation in separate partitions. Fraud is chronological and tied timestamps stay together.
- Compare a prior reference, ordinary logistic regression, class-weighted logistic regression, and class-weighted boosting. Compare prior correction and an independently fitted sigmoid.
- Evaluate ranking with average precision (AP), probability quality with Brier score and log loss, and review decisions with counts, precision, and recall. Test alternate budgets and inspect actual errors.

## Findings

| Question | What the holdout showed |
| --- | --- |
| Did sigmoid calibration improve ranking? | The selected model's AP stayed **0.281** in simulation and **0.696** in fraud. |
| What did calibration change? | Fraud Brier score fell from **0.02817** to **0.00050**. The budget-matched review list stayed the same in this run. |
| How many frauds did the frozen policy catch? | **41 of 52**, with **127 false alarms**. It reviewed **0.41%** of holdout transactions, after a **0.50%** development budget. |
| Which model ranked best on late fraud? | Weighted boosting reached **0.738 AP**. Weighted logistic remained the validation-selected model. |

![Precision–recall and calibration on the locked simulation and fraud holdouts.](figures/ranking_and_calibration.png)

## Limitations

The fraud dataset covers two days and has anonymized features with unknown label delays. Its holdout comprises only seven one-hour blocks. The block interval is a sensitivity check, and results do not establish real review capacity or fraud prevention costs. The simulation reflects a single generator. Raw fraud data are fetched from the public source and kept local.

## Run

From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m jupyterlab
```

The notebook checks the data archive hash, reuses a cached archive from Project 03 if available, and otherwise downloads the TensorFlow mirror. For an offline run, save [creditcard.zip](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.zip) as `data/raw/creditcard.zip` under this folder. The notebook writes metrics and verified local policy bundles to `artifacts/`.

```powershell
python -m pip install -r 13-imbalanced-classification-benchmark/requirements-test.txt
python -m pytest 13-imbalanced-classification-benchmark/test_benchmark.py -q
```
