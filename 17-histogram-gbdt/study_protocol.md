# Optimization study protocol

The central comparison changes one variable at a time. Rebuild versus subtract uses the same one-thread trainer, cuts, input arrays, tree budgets and split criterion. Thread scaling uses the same subtraction algorithm and the same split.

## Datasets and leakage controls

| UCI dataset | Response | Holdout design | Features excluded |
| --- | --- | --- | --- |
| [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset) | Hourly rental count | Three 56-day test windows starting April 1, July 1 and October 1, 2012. Each model trains on earlier hours. | Timestamp and row ID, plus casual and registered counts, which add up to the target. |
| [Online News Popularity](https://archive.ics.uci.edu/dataset/332/online%2Bnews%2Bpopularity) | `log1p(shares)` | Three 70-day test windows after age cutoffs 365, 275 and 185 days before collection. Each model trains on older publications. | URL and age, with age used only for splitting. |
| [SGEMM GPU kernel performance](https://archive.ics.uci.edu/dataset/440/sgemm%2Bgpu%2Bkernel%2Bperformance) | `log1p(median of four observed run times)` | Group shuffle holdouts for seeds 17, 29 and 43. The whole tile family defined by `(MWG, NWG)` stays together. | All four response columns. |

The chronological windows use seed labels 17, 29 and 43 to keep identifiers consistent. They are fixed date splits, not shuffled repeats. The C++ learner has no stochastic sampling. All inputs come from the archived data, and both implementations construct cuts from training rows only. Bike weather fields describe conditions during the observed hour, so the task is retrospective estimation with concurrent weather. News uses packaged derived features whose publication-time availability would require separate verification. SGEMM scores new tile families on one historical kernel and measurement setup.

The archive URLs, file names and SHA-256 values are pinned in [study_data.py](study_data.py). Raw archives stay in `data/raw/` and are excluded from Git. Attribution and license are available from the UCI dataset pages above.

## Controlled fits

- Fixed ceiling of 32 trees, learning rate 0.10, maximum depth 5, up to 20 leaves, minimum leaf size 16, L2 penalty 1 and 64 bins per feature.
- Clean grid on all nine splits. Rebuild at one thread, subtraction at one and four threads, and LightGBM 4.6.0 at one thread.
- News and SGEMM at seed 29 add subtraction at two/eight threads and LightGBM at four. The one-thread C++ pair has three total repeats on those two splits. The repeat measurements hold prediction data fixed and characterize run-to-run timing noise.
- The clean study verifies internal C++ tree topology and test prediction parity across modes. LightGBM is an external reference with its own binning and implementation details. Its settings use deterministic column-wise CPU training and all training rows for constructing bins.
- For the missing-value study, mask 20% of entries independently in three named features on News and SGEMM. Use a seeded generator, with distinct draws for train and test. Compare native routing, train-only median imputation using the same C++ booster, and native LightGBM. Report all test rows and the subset with a masked feature. This is a controlled stress test for synthetic missingness on real covariates.

## What is measured

Each fit runs sequentially in a fresh process, in a seeded shuffled order. Both libraries are loaded in every worker. BLAS threads are capped at one. Time includes model fitting, recording the C++ profile clocks and median imputation where relevant. It excludes fixture loading, imports and prediction. The peak working set is the process high-water mark recorded immediately after fit. The CSV includes the pre-fit high-water mark, so readers can see the size of the pre-existing interpreter and input footprint. Neither value isolates the model's heap.

A second pass measures fit times in randomized blocks in one interpreter. Each dataset and split gets three repeats of the clean grid, and the 2/8-thread and 4-thread LightGBM cases at the anchor splits also get three repeats. We shuffle blocks and the model order inside each block. This second pass supplies the headline timing and profiling comparisons. The original fresh-process timings remain in the raw CSV, including an unusually slow News fit observed during background workstation activity. Peak process memory comes only from the fresh-process runs. The in-process timing recheck drops all process memory readings.

RMSE and MAE use the target scale in the table. The baseline predicts the training mean. The report compares each rebuild/subtraction pair on the same split and uses the repeated runs for timing context. It treats the chronological and grouped holdouts as distinct measured blocks rather than independent samples for an inferential confidence interval.

[Runner](optimization_study.py) · [Raw fits](optimization_runs.csv) · [Timing recheck](timing_runs.csv) · [Parity checks](optimization_parity.csv)
