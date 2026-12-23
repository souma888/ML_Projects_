# Clustering & PCA Study — Results

A method can repeatedly produce compact groups and still miss the shape that generated the data. That is clearest on two moons, where the selected Gaussian mixture was stable but mixed the known groups. DBSCAN recovered the arcs and was much more sensitive to irrelevant dimensions.

## 1. Audit and PCA

| Dataset | Development rows | Held-out rows | Fit feature SD ratio | Duplicates in development |
| --- | --- | --- | --- | --- |
| Wine | 133 | 45 | 2417.8 | 0 |
| Two moons | 360 | 120 | 2.3 | 0 |

| Dataset | Representation | Components | Development variance retained |
| --- | --- | --- | --- |
| Wine | PCA 2 | 2 | 55.0% |
| Wine | PCA 90% | 8 | 92.0% |
| Two moons | PCA 2 | 2 | 100.0% |
| Two moons | PCA 90% | 2 | 100.0% |

Raw wine chemistry measurements span very different numeric scales, led by proline. A 2D visualization shows only part of that variance. The PCA used for scoring candidates is fitted inside each fold, while the variance table describes full development fits.

## 2. Label-free validation

| Dataset | Family | Representation | Selected setting | Mean utility | Fold SD | Coverage |
| --- | --- | --- | --- | --- | --- | --- |
| Wine | GMM | scaled | 3 | 0.631 | 0.019 | 100.0% |
| Wine | K-means | PCA 2 | 3 | 0.630 | 0.019 | 100.0% |
| Wine | DBSCAN | PCA 2 | 5 / 0.75 | 0.542 | 0.024 | 88.3% |
| Two moons | GMM | scaled | 2 | 0.746 | 0.012 | 100.0% |
| Two moons | K-means | scaled | 2 | 0.746 | 0.013 | 100.0% |
| Two moons | DBSCAN | scaled | 8 / 0.9 | 0.694 | 0.011 | 97.5% |

A DBSCAN setting shows minimum neighbors and the training distance quantile. All silhouettes use only assigned rows and a standardized scoring space shared across candidates. The utility also incorporates rejection coverage. For wine, scaled GMM and the two-component K-means were very close. The label-free criterion selected GMM before held-out labels were opened.

## 3. Held-out geometry and stability

| Dataset | Model | Coverage | Silhouette | ARI all | ARI assigned | Median refit ARI |
| --- | --- | --- | --- | --- | --- | --- |
| Wine | GMM | 100.0% | 0.268 | 0.802 | 0.802 | 0.834 |
| Wine | K-means | 100.0% | 0.286 | 0.862 | 0.862 | 0.928 |
| Wine | DBSCAN | 82.2% | 0.263 | 0.655 | 0.930 | 0.580 |
| Wine | Fixed K-means k=2 | 100.0% | 0.234 | 0.361 | 0.361 | 0.826 |
| Two moons | GMM | 100.0% | 0.484 | 0.440 | 0.440 | 1.000 |
| Two moons | K-means | 100.0% | 0.487 | 0.440 | 0.440 | 0.967 |
| Two moons | DBSCAN | 95.8% | 0.398 | 0.921 | 1.000 | 0.968 |
| Two moons | Fixed K-means k=2 | 100.0% | 0.487 | 0.440 | 0.440 | 0.967 |

The selected Wine GMM scored 0.634 on holdout utility versus 0.480 for the size-preserving shuffle. The two-moons GMM scored 0.742 versus 0.500. This checks whether the assigned groups are geometrically meaningful relative to random assignment.

On wine, DBSCAN achieved **0.930 assigned-only ARI** with **82.2% coverage**. Scoring every row, including rejections, lowered ARI to **0.655**. That difference shows why coverage belongs beside assigned-only scores. On two moons, GMM's nearly perfect refit stability coexisted with much weaker generator agreement than DBSCAN. Stable clusters can still represent the wrong structure for a particular goal.

## 4. Nuisance-feature stress test

| Model | Clean ARI | Noise-added ARI | Clean coverage | Noise-added coverage |
| --- | --- | --- | --- | --- |
| GMM | 0.440 | 0.534 | 100.0% | 100.0% |
| K-means | 0.440 | 0.534 | 100.0% | 100.0% |
| DBSCAN | 0.921 | -0.002 | 95.8% | 97.5% |

The six added columns were independent of the labels. The experiment keeps the same original rows, settings, and label-free model choices. Under this one noise draw, compact models gained some measured agreement and DBSCAN lost the curved structure while retaining high assignment coverage. Adding unrelated features can change the geometry even when no new label information has been supplied.

## 5. Individual assignments and verification

The notebook inspects 12 wine rows, ordered by mismatch with the cluster's descriptive cultivar majority and then by silhouette. The majority mapping is only a way to read cases. The reported ARI uses the assignments directly. Both fitted bundles reproduce their original assignments after reload, and the offline suite exercises rejection and data-transform behavior.

The holdouts are small. Synthetic results are specific to this generator, distance scale, and nuisance draw. Independent replication would require additional sources or known groups. [Open the executed notebook](clustering_pca_study.ipynb)
