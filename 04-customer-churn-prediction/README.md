# Customer Churn Prediction

Can account and service information identify customers likely to churn in this telecom sample?

[Notebook](customer_churn_prediction.ipynb) · [Run results](results.md)

The notebook selects a pipeline on cross-validation, chooses a threshold with out-of-fold scores, and reviews missed churn by contract type. It exports the fitted preprocessing and model together.

Dataset: [IBM Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d). The notebook downloads the archive or file when needed. For an offline run, save [the source file](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) as `data/raw/Telco-Customer-Churn.csv` in this folder. Install the [repository dependencies](../requirements.txt) and run all cells in Jupyter.
