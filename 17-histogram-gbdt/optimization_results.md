# Histogram subtraction, missing values and thread scaling

The study asks whether the C++ trainer can fit the same trees with fewer histogram updates. It compares the reference builder with subtraction under identical settings, then separates that change from OpenMP scaling and missing-value routing.

**Main result.** Subtraction improved one-thread fit time by **1.52–1.58×** across the three dataset medians and reduced histogram accumulator work by **47–59%**. All **26** C++ parity checks produced identical tree structures and **zero** maximum absolute difference in held-out predictions on this run.

[Study protocol](study_protocol.md) · [Executed notebook](histogram_optimization.ipynb) · [Fresh-process fits](optimization_runs.csv) · [Timing recheck](timing_runs.csv) · [Split and prediction parity](optimization_parity.csv)

## Data and measurement

Bike Sharing used three chronological holdouts with 10,821–15,211 training rows. Online News used three publication windows with 18,511–28,351 training rows and 58 features. SGEMM held out whole tile families and used 171,840–194,976 training rows. Hyperparameters were fixed across splits. Bike error is in rental counts. News and SGEMM are scored on their `log1p` targets.

The run generated 68 fresh-process fits, 126 timing-recheck fits and the 26 structural comparisons. Fit and phase times below come from the timing recheck. Each configuration was randomized within a block and repeated three times. The fresh-process data supplies the peak working set and masked error figures. It includes a slow News fitting run during unrelated workstation activity. The original observation remains visible in the raw CSV.

Hardware was an Intel Core i7-14700HX running Windows 11, Python 3.13.9, MSVC 14.51.36231 with OpenMP, and LightGBM 4.6.0. Paired speedups summarize split-level ratios and may differ from the ratio of the two displayed time medians.

## One-thread ablation

| Dataset | Rebuild fit (ms) | Subtraction fit (ms) | Paired speedup | Fewer accumulator updates | Peak change (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bike Sharing | 145.1 | 100.2 | 1.52× | 55.1% | -0.1 |
| Online News | 1160.5 | 755.2 | 1.54× | 59.0% | 0.1 |
| SGEMM | 2339.7 | 1485.3 | 1.58× | 47.5% | 0.0 |

Histogram construction was the largest timed phase in the rebuilding model on all three workloads. News spent about 755 ms constructing histograms and 109 ms scanning splits. Subtraction reduced construction to roughly 330 ms while leaving scan time near 111 ms. News still spent roughly 204 ms binning. SGEMM's smaller number of distinct feature values made the subtraction pass especially cheap, even though it had many more rows. Subtraction also left roughly 175 ms of partitioning and 139 ms of boosting updates on SGEMM.

| Dataset | Builder | Binning (ms) | Build histograms (ms) | Subtract (ms) | Scan splits (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Bike Sharing | Rebuild | 6.8 | 94.6 | 0.0 | 13.1 |
| Bike Sharing | Subtraction | 7.3 | 44.9 | 0.4 | 13.6 |
| Online News | Rebuild | 186.6 | 755.3 | 0.0 | 108.6 |
| Online News | Subtraction | 204.2 | 329.5 | 3.4 | 110.9 |
| SGEMM | Rebuild | 55.8 | 1862.7 | 0.0 | 57.6 |
| SGEMM | Subtraction | 57.6 | 1006.5 | 0.2 | 59.8 |

![Median fit time by measured phase for each dataset and builder](figures/histogram_profile.png)

The fresh-process peak differences between the C++ builders were below 0.35 MiB in magnitude across individual splits. That measurement includes loaded libraries and the OS working set. It gives little resolution for the extra live histogram buffers.

## Thread scaling

The two anchor splits below use identical data and the same subtraction algorithm. Each cell shows the median and min–max range over three repeats.

| Threads | News median (min–max), ms | SGEMM median (min–max), ms |
| ---: | ---: | ---: |
| 1 | 755.2 (736.0–778.0) | 1485.3 (1429.0–1537.3) |
| 2 | 477.1 (450.7–480.7) | 984.2 (979.2–988.9) |
| 4 | 358.1 (332.3–411.5) | 720.3 (720.3–726.3) |
| 8 | 462.7 (443.9–515.3) | 911.5 (873.2–925.6) |

Four threads gave the shortest median fit for both anchors. Eight threads were about **29% slower on News** and **27% slower on SGEMM** than four. The implementation keeps sample partitioning, the root residual sum and heap decisions serial. More threads can also add scheduling overhead and contend for the same memory bandwidth. The study did not isolate the contribution of each cause.

On the 184,064-row SGEMM anchor, fit time fell from **2.34 s** with one-thread rebuilding to **1.49 s** with one-thread subtraction and **0.72 s** with four-thread subtraction. Together those changes gave a **3.25× speedup** over rebuilding. The external four-thread LightGBM median was **0.58 s** on that split.

## Predictive quality on the clean data

| Dataset | Training-mean RMSE | C++ RMSE | LightGBM RMSE | LightGBM fit (ms) |
| --- | ---: | ---: | ---: | ---: |
| Bike Sharing | 235.2680 | 97.3337 | 96.0499 | 89.5 |
| Online News | 0.9144 | 0.8359 | 0.8364 | 502.7 |
| SGEMM | 0.9719 | 0.8379 | 0.6354 | 1335.5 |

Median RMSE on Bike and News was close to LightGBM under the fixed tree budget. Comparisons between libraries include different bin construction and split-selection implementations. In particular, the SGEMM median hides a sizeable gap on the seed-29 holdout, where C++ scored **0.8379** and LightGBM **0.6354**. This is a predictive difference between learners. The subtraction ablation preserves the original C++ result.

### Where the SGEMM gap came from

On seed 29, two held-out tile families explain about **93%** of the C++ model's excess squared error relative to LightGBM. The C++ model overpredicted log runtime by **0.733** on average for the 32×128 family and by **0.608** for 128×32. LightGBM's corresponding mean errors were about **0.006** and **0.034**. On seed 43, both models had nearly the same errors by family. The largest family, 128×128, had about 59% of that test set and an RMSE of **1.092** for each model. The group split makes this failure on new tile families visible. [Tile-level results](sgemm_slices.csv) · [Reproduce the error analysis](sgemm_slices.py)

## Missing-data stress test

The masks cover three prespecified features on News and SGEMM. Each selected feature is independently masked at 20% in train and test. About 49% of test rows have at least one masked value. These are medians over the three measured splits.

| Dataset | Policy | All-row RMSE | Affected-row RMSE | Complete-row RMSE |
| --- | --- | ---: | ---: | ---: |
| Online News | C++ native | 0.8370 | 0.8513 | 0.8228 |
| Online News | C++ train-median | 0.8367 | 0.8512 | 0.8225 |
| Online News | LightGBM native | 0.8369 | 0.8513 | 0.8227 |
| SGEMM | C++ native | 0.8073 | 0.8995 | 0.7074 |
| SGEMM | C++ train-median | 0.8559 | 0.9344 | 0.8750 |
| SGEMM | LightGBM native | 0.8009 | 0.8972 | 0.6960 |

Native C++ routing gave lower overall RMSE than train-median imputation on two of three SGEMM splits, and lower affected-row RMSE on one of three. News differences between the C++ policies were small. Native routing handles NaNs without a separate preprocessing pass and is tested when missing values carry signal, when a column is all missing, and when a missing value appears only at prediction time. The real-data masks are synthetic and do not establish performance under naturally missing or informative real features.

## Verification and limits

- The 26 comparisons cover the C++ variants, thread counts and repeated timing cases in the fresh-process grid. They match every internal split, including thresholds, NaN direction and child topology, and compare held-out values at absolute and relative tolerances of `1e-10`.
- The OpenMP build passed 20 tests. A separate serial build passed 19 and skipped the OpenMP-only test. Tests include an independent exhaustive stump search with missing values, arithmetic checks, refit behavior and operation-count checks.
- The benchmark uses three measured datasets and one CPU. Bike and News holdouts are chronological blocks, and SGEMM is grouped by tile shape. The split medians describe these evaluated cases. The study does not establish an overall accuracy ranking across datasets or a universal thread count.
- Wider arrays, natural missingness and other CPU architectures can shift the costs. Training and evaluation are limited to dense squared-error regression.
