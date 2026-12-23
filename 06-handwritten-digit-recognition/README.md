# Handwritten Digit Recognition (MNIST)

How well can standard CPU classifiers recognize 28×28 handwritten digits on the official MNIST split?

[Notebook](handwritten_digit_recognition_mnist.ipynb) · [Run results](results.md) · [8×8 digits warm-up](handwritten_digit_recognition_warmup.ipynb) · [warm-up results](digits-warm-up-results.md)

The notebook selects a model on a split from the official training set, refits it on all 60,000 training images, and evaluates once on the official 10,000-image test set.

Dataset: [MNIST via Keras](https://keras.io/api/datasets/mnist/). The notebook downloads the archive or file when needed. For an offline run, save [the source file](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) as `data/raw/mnist.npz` in this folder. Install the [repository dependencies](../requirements.txt) and run all cells in Jupyter.
