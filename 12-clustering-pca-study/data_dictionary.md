# Data dictionary

## Wine chemistry

[UCI Wine, Aeberhard and Forina](https://archive.ics.uci.edu/dataset/109/wine), CC BY 4.0. The study uses scikit-learn's bundled version, with 178 Italian wine samples and 13 measured features. One row is a wine sample. The cultivar codes `0`, `1`, and `2` are used only after clustering choices are frozen. Source DOI [10.24432/C5PC7J](https://doi.org/10.24432/C5PC7J).

| Feature group | Columns |
| --- | --- |
| Alcohol, acids and minerals | `alcohol`, `malic_acid`, `ash`, `alcalinity_of_ash`, `magnesium` |
| Phenolic measurements | `total_phenols`, `flavanoids`, `nonflavanoid_phenols`, `proanthocyanins` |
| Optical measurements and proline | `color_intensity`, `hue`, `od280/od315_of_diluted_wines`, `proline` |

Columns use their published numeric scales. The experiment does not convert measurements to common physical units. Scaling is a fitted transformation.

## Synthetic control

One row is a coordinate sample from scikit-learn's `make_moons`, with 480 points, noise 0.09 and a fixed seed. The notebook uses `x` and `y_scaled_units`; the second coordinate is multiplied by four. The generator label identifies the source moon. The nuisance experiment appends six independent normal columns called `noise_1` through `noise_6` and retains the original split and generator labels.

DBSCAN assigns label `-1` to an unseen point if it has no training core within the fitted radius. The reported coverage is the fraction of assigned rows.
