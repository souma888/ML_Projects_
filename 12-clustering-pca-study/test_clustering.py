import joblib
import numpy as np
import pytest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import FunctionTransformer

from clustering import assign_clusters, fit_candidate, partition_metrics


def test_dbscan_assigns_near_core_and_rejects_far_query():
    train = np.array([[0.0], [0.1], [4.0], [4.1]])
    model = DBSCAN(eps=0.25, min_samples=2).fit(train)
    labels = assign_clusters((FunctionTransformer(), model), [[0.05], [4.2], [2.0]])
    np.testing.assert_array_equal(labels, [0, 1, -1])


def test_dbscan_without_cores_marks_every_query_as_noise():
    model = DBSCAN(eps=0.1, min_samples=3).fit([[0.0], [2.0]])
    np.testing.assert_array_equal(
        assign_clusters((FunctionTransformer(), model), [[0.0], [9.0]]), [-1, -1]
    )


def test_partition_score_accounts_for_rejected_rows():
    points = np.array([[0.0], [0.1], [4.0], [4.1], [9.0]])
    result = partition_metrics(points, np.array([0, 0, 1, 1, -1]))
    assert result["coverage"] == pytest.approx(0.8)
    assert result["utility"] == pytest.approx(0.8 * (1 + result["silhouette"]) / 2)


@pytest.mark.parametrize("labels", [[-1] * 5, [0] * 5, [0, 1, -1, -1, -1]])
def test_degenerate_partitions_have_no_utility(labels):
    result = partition_metrics(np.arange(5).reshape(-1, 1), np.array(labels))
    assert result["utility"] is None


def test_fit_keeps_scaling_on_training_rows_and_bundle_reloads(tmp_path):
    train = np.array([[0.0, 1.0], [0.2, 0.9], [5.0, 5.1], [5.1, 5.2]])
    query = np.array([[0.1, 1.1], [9.0, 9.0]])
    fitted = fit_candidate(train, "K-means", 2, "scaled", 42)
    np.testing.assert_allclose(fitted[0].mean_, train.mean(axis=0))
    file = tmp_path / "cluster.joblib"
    joblib.dump(fitted, file)
    np.testing.assert_array_equal(
        assign_clusters(joblib.load(file), query), assign_clusters(fitted, query)
    )
