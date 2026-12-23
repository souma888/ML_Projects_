# Wine Quality Predictor

How closely can chemical measurements predict the rating of a red wine?

[Notebook](wine_quality_predictor.ipynb) · [Run results](results.md)

This benchmark treats the ordinal quality score as numeric. It keeps duplicate chemistry profiles together and compares a median baseline, Ridge, and a tree ensemble.

Dataset: [UCI Wine Quality, Cortez et al.](https://archive.ics.uci.edu/dataset/186/wine+quality). The notebook downloads the archive or file when needed. For an offline run, save [the source file](https://archive.ics.uci.edu/static/public/186/wine+quality.zip) as `data/raw/wine+quality.zip` in this folder. Install the [repository dependencies](../requirements.txt) and run all cells in Jupyter.
