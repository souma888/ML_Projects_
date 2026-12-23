# Recommendation Engine

Does item–item similarity surface more of MovieLens than a popularity list, and what happens to ranking quality?

[Notebook](recommendation_engine.ipynb) · [Run results](results.md)

Compare popularity, item–item cosine, and cosine with co-rating shrinkage. The notebook uses three forward test windows, filters movies a user has already rated, and tracks both NDCG@10 and catalog coverage.

Dataset: [GroupLens MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/). The notebook downloads the archive or file when needed. For an offline run, save [the source file](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip) as `data/raw/ml-latest-small.zip` in this folder. Install the [repository dependencies](../requirements.txt) and run all cells in Jupyter.
