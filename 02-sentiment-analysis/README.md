# Sentiment Analysis

Does a word model or a character model do better at separating positive and negative movie reviews?

[Notebook](sentiment_analysis.ipynb) · [Run results](results.md)

The notebook fits TF–IDF inside cross-validation, compares word and character hashing on review excerpts and reviews confidently wrong predictions. The result applies to binary movie-review sentiment.

Dataset: [Pang and Lee's polarity dataset via NLTK](https://www.cs.cornell.edu/people/pabo/movie-review-data/). The notebook downloads the archive or file when needed. For an offline run, save [the source file](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/movie_reviews.zip) as `data/raw/movie_reviews.zip` in this folder. Install the [repository dependencies](../requirements.txt) and run all cells in Jupyter.
