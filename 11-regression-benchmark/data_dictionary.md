# Data dictionary

## Bundled diabetes regression dataset

One row is a patient in the published 442-row diabetes benchmark. The target is the recorded quantitative disease-progression measure one year after baseline. The notebook uses `load_diabetes(as_frame=True, scaled=False)` so the input scaler learns only from training rows. [scikit-learn dataset reference](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html)

| Field | Published description |
| --- | --- |
| `age`, `sex` | Age and the source sex code |
| `bmi`, `bp` | Body mass index and average blood pressure |
| `s1`–`s6` | Six serum measurements. The original documentation is incomplete for some fields. |
| `target` | Numeric disease-progression measure one year after baseline |

The feature names and target are used as supplied by scikit-learn. This project links its upstream documentation and does not ship a separate copy of the dataset. The analysis is a statistical benchmark.

## Seeded nonlinear simulation

One row is a synthetic continuous-outcome observation. Features `x0`–`x5` are independent uniform draws on [−3, 3]. The target combines a sinusoid of `x0`, a squared `x1` term, and an interaction between `x2` and `x3`. Additive Gaussian noise has scale 0.45 for `x0 ≤ 0` and 2.5 for `x0 > 0`. Features `x4` and `x5` are distractors.

The target-corruption experiment adds a fixed-magnitude signed error to a seeded 5% sample of fitting labels per trial. Calibration and holdout labels retain their original values.

## Diagnostic fields

A residual is actual minus predicted. A positive residual indicates underprediction. Actual-target bands use fitting-target tertiles. Noise regions are simulation-only labels supplied by the generator. A covered prediction has an absolute error within the radius computed on the calibration rows. The case-review index is the original zero-based source row.
