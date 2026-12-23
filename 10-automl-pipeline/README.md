# AutoML Pipeline

**Does a larger search beat a simple baseline when the split reflects how the model will be used?** This project benchmarks a small tabular classification search on UCI wine and a seeded repeated-campaign fixture. The same code handles custom labeled CSV files.

[Executed notebook](automl_pipeline.ipynb) · [Results](results.md) · [Data dictionary](data_dictionary.md) · [Tests](test_compare_models.py)

## Protocol

- Freeze a stratified holdout and use nested CV to evaluate the search procedure. Fold-local pipelines impute, scale, and encode inputs.
- Compare four-candidate and nine-candidate budgets on the same splits. Report a dummy baseline, untuned logistic baseline, final search score, outer-fold estimates, and holdout performance.
- Use group-aware splits when a group column is supplied or exact profiles repeat. The controlled campaign comparison illustrates how an ID can offer a shortcut when rows from one campaign cross folds.

## Findings

| Comparison | Result |
| --- | --- |
| Wine, standard budget | Selected SVM achieved **0.974** holdout macro F1. Untuned logistic scored **1.000** on 41 wines. |
| Grouped campaigns, standard budget | Selected logistic achieved **0.427** on 144 rows from unseen campaigns. The quick budget achieved **0.436**. |
| Campaign ID stress | Mean macro F1 was **0.555** under row-wise validation versus **0.429** with campaigns held together. |

![Locked confusion matrices for the standard AutoML policy on wine and grouped campaigns.](figures/holdout_confusion.png)

## Run

From the repository root:

```powershell
python -m pip install -r requirements.txt
python 10-automl-pipeline/compare_models.py --budget quick --output-dir 10-automl-pipeline/artifacts/example
```

For a labeled CSV with known groups:

```powershell
python 10-automl-pipeline/compare_models.py --csv data.csv --target label --groups campaign --budget standard --output-dir 10-automl-pipeline/artifacts/custom
```

Use `--groups` for a repeated-entity column. The CLI excludes that column from model inputs. It writes the candidate leaderboard, nested fold results, per-class report, test metrics and a verified fitted bundle. The bundled runs require no network access.

```powershell
python -m pip install -r 10-automl-pipeline/requirements-test.txt
python -m pytest 10-automl-pipeline/test_compare_models.py -q
```

## Limitations

The search covers a small tabular classification grid. With no explicit groups, exact repeated profiles trigger grouped splitting. Near duplicates and unrecorded dependencies need a separate data audit. If rows are chronological, choose a time-based protocol before using these estimates. Holdout scores use familiar datasets and small samples.
