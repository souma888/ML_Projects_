# Leakage-Resistant Model Selection

How much can a model's score change when training or model selection sees information that would be unavailable at prediction time? This study uses white-wine quality and spam detection as real benchmarks, then uses controlled simulations to isolate failures the public datasets cannot show.

[Executed notebook](leakage_resistant_model_selection.ipynb) · [Full results and interpretation](results.md) · [Data dictionary](data_dictionary.md) · [Tests](test_evaluation.py)

## Data

| Dataset | What one row represents | Target | Rows |
| --- | --- | --- | ---: |
| [White Wine Quality, Cortez et al.](https://archive.ics.uci.edu/dataset/186/wine+quality) | A white-wine sample with measured physicochemical properties | Ordinal quality rating | 4,898 |
| [Spambase, Hopkins et al.](https://archive.ics.uci.edu/dataset/94/spambase) | An email represented by word frequencies, character frequencies, and capitalization statistics | Spam or legitimate mail | 4,601 |

UCI lists both datasets under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The random-label, temporal, and model-search controls use synthetic data generated in the notebook.

## Method

I locked holdouts by exact feature profile, then compared row-wise and grouped cross-validation on the development data. To isolate duplicate exposure, I scored the same validation rows with and without matching profiles in training while holding the training size and target counts fixed. The simulations test global feature selection on random labels, an outcome-derived feature in a chronological split, and choosing the best validation score from a growing candidate pool.

I audit missing values, duplicates, class balance, feature ranges, IQR tails, and correlations on development data. The final model searches compare a regularized linear model, a decision tree, and Extra Trees using grouped nested cross-validation. A `ColumnTransformer` fits numeric preprocessing inside each fold. The search tries ten settings over three inner folds and four outer folds, followed by one final development-only search. The dummy and untuned linear baselines use the same evaluation folds. I use **mean absolute error (MAE)** for wine because it reports errors in rating points and gives each point of error equal weight. I use **average precision (AP)** for spam because it summarizes precision and recall across score thresholds. The locked holdouts compare the selected models with simple training-only baselines.

## Results

| Comparison | Result |
| --- | --- |
| Row-wise vs. grouped wine CV | MAE increased from **0.395** to **0.547** when matching profiles stayed together. |
| Row-wise vs. grouped spam CV | AP changed from **0.974** to **0.973** under the same grouping policy. |
| Matched wine test with intentional duplicate exposure | On the same evaluation rows, mean MAE fell from **0.551** to **0.423** across four trials. |
| Feature selection on random labels | Balanced accuracy was **49.7%** with fold-local selection and **73.5%** with global selection. |
| Simulated post-outcome feature | On identical future rows, AP was **0.529** using available inputs and **0.873** with the late feature. |
| Simulated search over 128 candidates | The chosen models averaged **63.2%** validation accuracy and **49.5%** independent test accuracy on random labels. |
| Locked holdouts | White wine **0.538 MAE** vs. **0.578 Ridge** and **0.649 median**. Spambase **0.970 AP** vs. **0.922 logistic** and **0.416 prior**. | 
| Spam operating point | The development-picked cutoff caught **326 of 378** spam emails and flagged **11 of 530** legitimate emails on the holdout. |

The row-wise and grouped folds have different compositions, so the matched-row experiment provides a more direct check on duplicate exposure. On the real datasets, the mean best inner score did not beat the mean outer score once both were expressed in the direction of improvement. The controlled search shows how that gap can emerge as the search grows.

## Key plots

![Duplicate exposure reduced error most on white-wine profiles with a match in training. Changes were smaller for spam.](figures/duplicate_exposure.png)

*The two panels use different horizontal scales. Positive bars represent lower wine MAE or higher spam AP. The matched and unmatched slices use the same validation rows in both versions.*

![On the simulated future holdout, the late review feature inflated average precision for both returning and new customers.](figures/temporal_leakage.png)

*Every protocol scores the same future records. The late-review flag was unavailable when predictions were supposed to be made.*

![With more random-label candidates, the selected validation accuracy rose while independent test accuracy stayed near chance.](figures/search_size.png)

*Each candidate budget uses the same ordered pool within a replicate. The validation and independent test blocks stay separate.*

![Held-out spam precision–recall, ROC and reliability curves, with the confusion matrix at the frozen cutoff.](figures/spam_holdout.png)

*The cutoff was set using grouped development predictions. The holdout false-positive rate was 2.08%, slightly above the 2% development budget. The notebook also reviews ten wine errors, ten spam errors, and permutation importance for both tasks.*

## Limitations

- Exact-profile grouping blocks identical measured inputs from crossing splits. Wine producer and batch IDs, email sender IDs, and acquisition timestamps are unavailable, so performance on those kinds of holdouts remains unknown.
- Repeated development splits reuse observations. Their score ranges describe sensitivity to the split. The paired holdout bootstrap measures uncertainty for these fitted models and this mix of held-out profiles.
- The fixed holdouts were evaluated in the earlier revision and are reused here for comparability. Fresh external data would be needed to independently replicate the updated procedure.
- The simulations use known data generators. Their measured effects depend on the chosen feature availability, label delay, and search size. They demonstrate the mechanisms without estimating their size in production.

## Run the study

From the repository root, install the [dependencies](../requirements.txt) and start Jupyter:

```powershell
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open [the notebook](leakage_resistant_model_selection.ipynb) and run all cells on a CPU. It downloads both archives if needed, prints their hashes, and writes machine-readable results to `artifacts/metrics.json`, full EDA tables to `artifacts/*_eda.csv`, and fitted bundles to `artifacts/white_wine_quality.joblib` and `artifacts/spambase.joblib`. Both bundles carry ordered feature names. The spam bundle includes the frozen cutoff.

For an offline run, save [Wine Quality](https://archive.ics.uci.edu/static/public/186/wine+quality.zip) as `data/raw/wine+quality.zip` and [Spambase](https://archive.ics.uci.edu/static/public/94/spambase.zip) as `data/raw/spambase.zip` inside this project folder.

## Tests

From the repository root, install the project test dependency and run the suite:

```powershell
python -m pip install -r 15-leakage-resistant-model-selection/requirements-test.txt
python -m pytest 15-leakage-resistant-model-selection/test_evaluation.py -q
```

The tests run offline and check shared-profile rejection, fixed-seed group folds, feature and label availability, preprocessing shape and finite outputs, cutoff selection, and model reloads. The notebook also checks both exports against the actual held-out predictions.
