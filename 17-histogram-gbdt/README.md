# 17 · Histogram GBDT in C++ with Python bindings

A C++17 gradient-boosted tree trainer for squared-error regression, with a NumPy API. The optimization study keeps the tree search and bin mapper fixed, then changes how histograms are built and how the work is scheduled.

[Optimization results](optimization_results.md) · [Executed notebook](histogram_optimization.ipynb) · [Study protocol](study_protocol.md) · [Algorithm](algorithm.md)

- **Reference and optimized modes.** Rebuild each candidate histogram or derive the larger child's histogram from its parent and smaller sibling.
- **Missing values.** Learn the default direction at every split. The model can learn a split that separates missing observations from all finite readings.
- **Parallel training and prediction.** OpenMP partitions work by feature or row. The serial path uses the same algorithm and provides a reference for checking split parity.
- **Profiling and diagnostics.** The fit profile separates binning, histogram construction, subtraction and split scan times. The study records tree structure, prediction parity, held-out error and peak process memory.

## Benchmark headline

On a held-out SGEMM split with 184,064 training rows, median fit time moved from **2.34 s** with rebuilding at one thread to **1.49 s** with subtraction and **0.72 s** with four threads. All 26 structure and prediction checks agreed with the C++ reference. The [writeup](optimization_results.md) also examines an accuracy gap versus LightGBM on two unseen tile families.

## Interactive demo

Open [Histogram Studio](demo/) by downloading the demo folder and opening its index.html. The toy examples run in the browser, and the speed explorer uses the recorded timing runs.

## Build and run

Use Python 3.11–3.13 and a C++17 compiler. On Windows, install Visual Studio Build Tools with the Desktop development with C++ workload. GCC with OpenMP is suitable on Linux. By default, the macOS build is serial. To build without OpenMP, set `HISTGBDT_OPENMP=0` before installing from source. Use a clean build directory when changing compiler flags.

```sh
python -m pip install .
python -m pip install -r requirements-bench.txt
python -m pytest -q
python optimization_study.py run
python timing_recheck.py
python sgemm_slices.py
```

The study downloads the checksummed UCI archives to `data/raw/` on the first run. It saves the benchmark rows and parity checks under `artifacts/optimization/`. For a smaller reproduction, use `python optimization_study.py run --datasets bike`. The timing recheck reports wall time in repeated, randomized blocks. The committed CSVs and notebook contain both runs.

```python
import numpy as np

from histgbdt import HistogramGBDT

X = np.arange(40, dtype=float).reshape(-1, 1)
y = 2 * X[:, 0] + 3
X[::7] = np.nan

threads = 4 if HistogramGBDT.parallel_enabled() else 1
model = HistogramGBDT(n_threads=threads, min_samples_leaf=4, profile=True)
model.fit(X, y)
print(model.predict([[5.0], [20.0], [np.nan]]))
print(model.fit_profile)
```

The API accepts dense arrays. Feature NaNs are supported and targets must be finite. Each model holds its fitted ensemble in process. Classification, sparse inputs and model serialization are outside the study's scope.

## First milestone

The [original benchmark](results.md) and [executed notebook](histogram_gbdt_benchmark.ipynb) record v0.1.0. The notebook preserves the executed outputs from that version.
