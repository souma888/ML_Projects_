# Anomaly Detection System

If an Isolation Forest sees only one population during training, does it rank another population as unusual?

[Notebook](anomaly_detection_system.ipynb) · [Run results](results.md)

This is a novelty-detection benchmark. Benign records define the reference profile, and malignant records provide labeled anomalies for retrospective evaluation. This experiment does not establish clinical diagnostic performance.

Dataset: [Bundled Wisconsin Diagnostic Breast Cancer measurements](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html). Install the [repository dependencies](../requirements.txt) and run all cells in Jupyter.
