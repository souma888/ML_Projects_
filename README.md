# Machine Learning Projects

Seventeen classical ML projects from Section 12 of my Python roadmap. Each folder has its own experiment and run notes. The AutoML project also includes a command-line tool for comparing models on a labeled CSV.

| Project | Results |
| --- | --- |
| [Spam Email Classifier](01-spam-email-classifier/) | [Run notes](01-spam-email-classifier/results.md) |
| [Sentiment Analysis](02-sentiment-analysis/) | [Run notes](02-sentiment-analysis/results.md) |
| [Credit Card Fraud Detection](03-credit-card-fraud-detection/) | [Run notes](03-credit-card-fraud-detection/results.md) |
| [Customer Churn Prediction](04-customer-churn-prediction/) | [Run notes](04-customer-churn-prediction/results.md) |
| [Loan Approval Predictor](05-loan-approval-predictor/) | [Run notes](05-loan-approval-predictor/results.md) |
| [Handwritten Digit Recognition (MNIST)](06-handwritten-digit-recognition/) | [Run notes](06-handwritten-digit-recognition/results.md) |
| [Recommendation Engine](07-recommendation-engine/) | [Run notes](07-recommendation-engine/results.md) |
| [Wine Quality Predictor](08-wine-quality-predictor/) | [Run notes](08-wine-quality-predictor/results.md) |
| [Anomaly Detection System](09-anomaly-detection-system/) | [Run notes](09-anomaly-detection-system/results.md) |
| [AutoML Pipeline](10-automl-pipeline/) | [Run notes](10-automl-pipeline/results.md) |
| [Regression Benchmark](11-regression-benchmark/) | [Run notes](11-regression-benchmark/results.md) |
| [Clustering & PCA Study](12-clustering-pca-study/) | [Run notes](12-clustering-pca-study/results.md) |
| [Imbalanced Classification Benchmark](13-imbalanced-classification-benchmark/) | [Run notes](13-imbalanced-classification-benchmark/results.md) |
| [Explainability and Fairness Study](14-explainability-fairness-study/) | [Run notes](14-explainability-fairness-study/results.md) |
| [Leakage-Resistant Model Selection](15-leakage-resistant-model-selection/) | [Run notes](15-leakage-resistant-model-selection/results.md) |
| [Predictive Maintenance with Early-Warning Alerts](16-predictive-maintenance/) | [Run notes](16-predictive-maintenance/results.md) |
| [Histogram GBDT in C++](17-histogram-gbdt/) | [Optimization study](17-histogram-gbdt/optimization_results.md) |

## Interactive demos

- [Histogram Studio](https://souma888.github.io/ML_Projects_/) walks through the dataset, histogram splits, tree growth, and recorded C++ timings.
- [Predictive maintenance replay](16-predictive-maintenance/demo/) shows alerts over individual engine runs.

To run the demos locally, download or clone the repository and open the corresponding index.html in a browser.

## Run a notebook

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Use Python 3.11–3.13. Open any project's notebook and run all cells. The projects with external data download it on first run, or use a local copy in `data/raw/`. The project READMEs link the downloads for offline use. The fraud dataset is about 69 MB compressed.

The notebooks run on a CPU. The repository records the executed outputs. Downloaded data and exported model files are generated locally.
