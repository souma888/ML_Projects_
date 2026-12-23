# 16 · Predictive Maintenance with Early-Warning Alerts

How early can we flag a turbofan failure if at most 10% of development engines may receive a premature first alert? The comparison uses NASA C-MAPSS FD001, a simulated run-to-failure dataset. One alert per engine makes the result easy to interpret as a maintenance decision.

[Executed notebook](predictive_maintenance.ipynb) · [Full results](results.md) · [Data dictionary](data_dictionary.md) · [Sensor replay](demo/index.html)

## Experiment

1. Split complete trajectories into 55 fitting engines, 20 threshold-selection engines and 25 locked holdout engines. Audit the fitting set before choosing sensor inputs.
2. Use four grouped CV folds to tune age-only logistic regression, sensor logistic regression and histogram gradient boosting. Fit rolling features from readings available at the current cycle.
3. Freeze each first-alert policy on the 20 threshold-selection engines. A useful warning arrives 5–30 cycles before failure. An earlier first alert counts as premature and a later one counts as late.
4. Evaluate the frozen policies on complete holdout runs and official truncated test runs. Compare rolling versus snapshot inputs and try a two-cycle confirmation rule for boosting.

## Locked holdout

| Policy at 10% calibration budget | Useful warnings | Premature alerts | Late alerts | Median useful lead |
| --- | ---: | ---: | ---: | ---: |
| Age-only logistic | 0/25 | 0 | 0 | — |
| Sensor logistic | 25/25 | 0 | 0 | 13 cycles |
| Histogram boosting | 25/25 | 0 | 0 | 10 cycles |
| Boosting using only current sensors | 24/25 | 0 | 1 | 8.5 cycles |
| Boosting with two-cycle confirmation | 25/25 | 0 | 0 | 12 cycles |

![Holdout counts and useful lead times](figures/holdout_results.png)

Sensor logistic gave the longest median lead on the complete runs. On the official prefixes, only 25 of 100 engines had any observed cycle in the useful window. Sensor logistic warned in time on 8 of those 25. The prefix result measures alerts visible by the cutoff. FD001 covers one simulated operating condition and fault mode, and 25 complete holdout engines give limited precision for the premature-alert rate.

## Run it

From the repository root, install the shared requirements and open [predictive_maintenance.ipynb](predictive_maintenance.ipynb) in JupyterLab. Run all cells. The first run downloads C-MAPSS into this project's `data/raw/`. For an offline run, put the [archive](https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1) at `data/raw/CMAPSSData.zip` first.

```sh
python -m pip install -r requirements.txt -r 16-predictive-maintenance/requirements-test.txt
cd 16-predictive-maintenance
python -m pytest -q
python -m nbconvert --to notebook --execute predictive_maintenance.ipynb --output-dir artifacts --output reproduced
```

The notebook writes metrics, serialized preprocessing and model pipelines, and replay traces under `artifacts/`. It verifies that the reloaded sensor model produces the same scores.

## Sensor replay

Download [index.html](demo/index.html) using GitHub's download control and open it in a browser. It runs offline. Use the engine selector and Play or scrub by cycle. Complete engine 1 is a useful boosting alert right at the five-cycle boundary. Censored engine 18 shows a trace that reached the warning window and ended without an alert from either model.

The replay embeds selected traces derived from the NASA C-MAPSS FD001 archive. See the [data dictionary](data_dictionary.md) for attribution and license.
