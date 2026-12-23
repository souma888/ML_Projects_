# Benchmark results

## Protocol

The target is held-out predictive error at a fixed budget of up to 60 trees, alongside wall-clock fitting time and peak resident process memory. We also report the RMSE of predicting the training target mean for every test row.

| Workload | Train rows | Test rows | Features | Split |
| --- | ---: | ---: | ---: | --- |
| Diabetes progression | 353 | 89 | 10 | Seeded 80/20 split of the unscaled bundled data |
| Friedman 1, small | 16,000 | 16,000 | 24 | First 16,000 training rows |
| Friedman 1, large | 64,000 | 16,000 | 24 | Same training pool with 48,000 more rows |

The [diabetes dataset](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_diabetes.html) has a continuous progression target. The two [Friedman 1](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.make_friedman1.html) workloads share the same generated test set. Five features contribute to the synthetic response, 19 are noise features, and the Gaussian noise standard deviation is 1. Data generation and splitting use seed 17. Bins come exclusively from the training rows.

Both models use a learning rate of 0.08, maximum depth of 5, maximum of 24 leaves, minimum leaf size of 10, L2 of 1 and a single training thread. The bin limits are 16, 64 and 255. LightGBM uses its CPU column-wise histogram mode, deterministic training, up to the full training set for bin construction and no missing-value routing. The specified leaf size and bin count are comparable settings. The libraries still differ in cut construction, split eligibility and internal data structures. See [LightGBM's parameters](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html) for the baseline settings.

Each cell in the fixed grid was repeated three times in fresh processes, with a seeded shuffled order. The fit timer includes validation, binning, and tree construction. It excludes imports, fixture loading and prediction. Reported peak memory is the process high-water mark immediately after fit and includes the input arrays, interpreter and imported libraries. Both libraries are loaded in each worker. The raw data includes the pre-fit high-water mark for context. Working set does not identify individual allocations or the memory retained by the fitted model.

**Run environment** — Intel Core i7-14700HX, Windows 11 build 26300, Python 3.13.9, MSVC 14.51.36231 release build, LightGBM 4.6.0 wheel, NumPy 2.3.5, pandas 2.3.3 and scikit-learn 1.7.2. The timing repeats share each split and seed. The ranges quantify runtime variation on this machine and do not measure uncertainty in test error.

[Raw measurements](benchmark_runs.csv) · [Analysis notebook](histogram_gbdt_benchmark.ipynb)

## Main comparison at 64 bins

| Workload | Model | RMSE | MAE | Median fit (ms) | Fit range (ms) | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Diabetes | C++ | 60.616 | 48.340 | 12.9 | 12.6–13.2 | 202.4 |
| Diabetes | LightGBM | 60.804 | 49.044 | 36.0 | 32.8–36.2 | 205.3 |
| Friedman 16k | C++ | 1.325 | 1.049 | 574.1 | 573.3–584.0 | 210.1 |
| Friedman 16k | LightGBM | 1.321 | 1.051 | 340.2 | 333.8–342.2 | 215.0 |
| Friedman 64k | C++ | 1.277 | 1.015 | 2354.8 | 2201.8–2448.9 | 222.6 |
| Friedman 64k | LightGBM | 1.273 | 1.012 | 1197.8 | 1166.6–1222.4 | 244.8 |

The training-mean RMSE was **77.086** on diabetes and **4.986** on both synthetic splits. Both boosters clear that reference.

- **Largest workload.** At 64,000 training rows and 64 bins, C++ was within **0.34%** of LightGBM's RMSE. It took **1.97×** as long to fit and its median peak working set was about **22 MiB lower**. Median pre-fit peaks were close to 218 MiB for both processes.
- **Effect of more training rows.** Moving from 16,000 to 64,000 training rows at 64 bins raised median fit time from 574 to 2,355 ms for C++ and from 340 to 1,198 ms for LightGBM. The corresponding ratios were **4.10×** and **3.52×**. These are two observed sizes on the same synthetic workload.
- **Small workload.** On diabetes, C++ fit in 12.9 ms against 36.0 ms for LightGBM at 64 bins. With 353 training rows, the comparison includes a large fixed-overhead component. The test set has 89 rows, so the small RMSE difference is descriptive.

## Bin sensitivity on the 64,000-row workload

| Max bins | C++ RMSE | LightGBM RMSE | C++ median fit (ms) | LightGBM median fit (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 1.313 | 1.321 | 2261.5 | 1346.5 |
| 64 | 1.277 | 1.273 | 2354.8 | 1197.8 |
| 255 | 1.270 | 1.276 | 2450.0 | 1400.0 |

For the C++ trainer, increasing the bin limit from 16 to 64 reduced RMSE by about 2.7%. Increasing it again from 64 to 255 brought another 0.6% reduction with additional fit time. LightGBM's lowest RMSE in this sweep occurred at 64 bins. More candidate boundaries did not consistently lower test error across implementations. The sweep leaves all bin settings visible and uses no holdout-based model selection.

## Interpretation limits

The bundled real dataset contributes just 89 test rows. The synthetic runs are two training sizes from one generator and one held-out slice. The three repeats quantify runtime variation and confirm deterministic predictions on those rows. Ranking stability across splits, wider feature sets and larger real regression tasks needs separate runs.

This is an end-to-end fit comparison. Timing includes bin construction, Python-interface costs and tree training. Differences in bin locations, data layout and histogram reuse can all affect the result. To isolate a systems change, keep the same bin mapper and compare a per-leaf scan with parent-minus-sibling histogram subtraction, with tests for unchanged splits and predictions before rerunning the benchmark.
