# Clustering & PCA Study

Which clustering patterns survive changes in scaling, projection, and training samples? I compare **K-means, Gaussian mixtures, and DBSCAN** on UCI wine chemistry and a controlled two-moons dataset.

[Executed notebook](clustering_pca_study.ipynb) · [Results](results.md) · [Data dictionary](data_dictionary.md) · [Tests](test_clustering.py)

## Method

- Reserve unlabeled holdouts and compare 64 settings per dataset across raw measurements, standardized inputs, two-component PCA, and PCA retaining at least 90% of training variance.
- Fit all transformations and clusters inside development folds. Compare partitions in one standardized scoring space while accounting for the fraction of rows each method assigns.
- Reveal external labels only at evaluation. Report adjusted Rand index (ARI), coverage, six refit-stability runs, and a matched synthetic nuisance-feature experiment.

## Findings

| Check | What happened |
| --- | --- |
| Wine PCA | Two components retained **55.0%** of development variance. The 90% projection needed **eight components**. |
| Wine holdout | The validation utility selected scaled GMM. K-means on two PCs had higher cultivar agreement on the holdout (**0.862** ARI versus **0.802**). |
| Curved synthetic groups | DBSCAN reached **0.921** holdout ARI at **95.8% coverage**. Both compact models were near **0.440** ARI. |
| Nuisance features | Adding six independent noise columns dropped DBSCAN to about **0 ARI**, even though it still assigned **97.5%** of rows. |

![Locked wine and two-moons rows, showing external labels alongside the three selected clustering assignments.](figures/holdout_partitions.png)

The plot uses two components for display. Models can be fitted in a different representation. Gray crosses are DBSCAN rejections.

## Limitations

The study uses 45 held-out wines and one synthetic shape. The cultivar labels are an external comparison and can disagree with chemically meaningful structure. The validation score prioritizes compact groups under a particular distance definition. For new DBSCAN rows the notebook uses a nearest-core rule. Another assignment rule, distance metric, or data source can change the conclusions.

## Run

From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m jupyterlab
```

On Windows with MKL, set `$env:OMP_NUM_THREADS='1'` before starting Jupyter to avoid scikit-learn's warning for small K-means fits. The notebook runs offline with bundled wine data and saves metrics and verified fits under `artifacts/`.

```powershell
python -m pip install -r 12-clustering-pca-study/requirements-test.txt
python -m pytest 12-clustering-pca-study/test_clustering.py -q
```
