# Spam Email Classifier

How much spam can we flag without burying legitimate mail? This experiment uses [UCI Spambase](https://archive.ics.uci.edu/dataset/94/spambase), a collection of labeled emails represented by word frequencies, character frequencies, and capitalization statistics.

[Notebook](spam_email_classifier.ipynb) · [Results](results.md)

Open the notebook in Jupyter and run all cells. It looks for `data/raw/spambase.zip` in this project folder and fetches the official archive when the local copy is missing. For an offline run, [download the archive](https://archive.ics.uci.edu/static/public/94/spambase.zip) and put it there before opening the notebook.

I compare a dummy baseline, logistic regression, and histogram gradient boosting. Similarity is measured here by exact feature matches. Matching rows stay on the same side of each split, and the decision threshold is chosen on validation data before the held-out evaluation. I also compare results with and without two features UCI identifies as specific to the mail collection.

The export cell saves a fitted classifier, its threshold, and the expected feature columns. Spambase contains derived features, so the artifact takes that feature table as input. It cannot receive raw email text. Only load a joblib file you trust.

Dataset credit goes to Mark Hopkins, Erik Reeber, George Forman and Jaap Suermondt, UCI Machine Learning Repository, [DOI 10.24432/C53G6X](https://doi.org/10.24432/C53G6X), CC BY 4.0.
