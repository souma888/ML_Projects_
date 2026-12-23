# Credit Card Fraud Detection

How many frauds can we catch if only a small fraction of transactions can be reviewed?

[Notebook](credit_card_fraud_detection.ipynb) · [Run results](results.md)

The notebook trains on earlier transactions and estimates recall on a later holdout. It compares a class-weighted linear model and boosting against the fraud prevalence.

Dataset: [European card transactions, mirrored by TensorFlow](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data). The notebook downloads the archive or file when needed. For an offline run, save [the source file](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.zip) as `data/raw/creditcard.zip` in this folder. Install the [repository dependencies](../requirements.txt) and run all cells in Jupyter.
