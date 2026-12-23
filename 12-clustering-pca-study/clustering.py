"""Fit a clustering candidate and score a partition on a fixed distance scale."""

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits


def representation(name):
    if name == "raw":
        return FunctionTransformer()
    if name == "scaled":
        return StandardScaler()
    components = 2 if name == "PCA 2" else 0.90
    return make_pipeline(
        StandardScaler(), PCA(n_components=components, svd_solver="full")
    )


def fit_candidate(X_train, method, setting, space, seed):
    transform = representation(space).fit(X_train)
    train = transform.transform(X_train)
    if method == "K-means":
        model = KMeans(n_clusters=setting, n_init=10, random_state=seed)
        # Tiny fits on Windows/MKL can leak memory with multiple OpenMP threads.
        with threadpool_limits(limits=1, user_api="openmp"):
            return transform, model.fit(train)
    elif method == "GMM":
        model = GaussianMixture(
            n_components=setting, covariance_type="full", n_init=3, random_state=seed
        )
    else:
        min_samples, quantile = setting
        neighbors = NearestNeighbors(n_neighbors=min_samples).fit(train)
        radii = neighbors.kneighbors(train, return_distance=True)[0][:, -1]
        eps = max(float(np.quantile(radii, quantile)), np.finfo(float).eps)
        model = DBSCAN(eps=eps, min_samples=min_samples)
    return transform, model.fit(train)


def assign_clusters(fitted, X):
    """Assign DBSCAN queries only when they are within eps of a training core."""
    transform, model = fitted
    values = transform.transform(X)
    if not isinstance(model, DBSCAN):
        return model.predict(values)

    labels = np.full(len(values), -1, dtype=int)
    if not len(model.core_sample_indices_):
        return labels

    nearest_core = NearestNeighbors(n_neighbors=1).fit(model.components_)
    distances, indices = nearest_core.kneighbors(values)
    close = distances[:, 0] <= model.eps
    core_labels = model.labels_[model.core_sample_indices_]
    labels[close] = core_labels[indices[close, 0]]
    return labels


def partition_metrics(reference, labels, min_coverage=0.60):
    """Use common reference distances and give rejected rows zero utility."""
    assigned = labels != -1
    coverage = float(assigned.mean())
    n_clusters = int(np.unique(labels[assigned]).size)
    valid = coverage >= min_coverage and 2 <= n_clusters < assigned.sum()
    silhouette = (
        float(silhouette_score(reference[assigned], labels[assigned]))
        if valid
        else None
    )
    utility = coverage * (1 + silhouette) / 2 if valid else None
    return {
        "coverage": coverage,
        "clusters": n_clusters,
        "silhouette": silhouette,
        "utility": utility,
    }
