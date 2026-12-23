import numpy as np
import pytest

from histgbdt import HistogramGBDT


def stump(**kwargs):
    return HistogramGBDT(
        n_estimators=1, max_depth=1, learning_rate=1, min_samples_leaf=1, l2=0, **kwargs
    )


@pytest.mark.parametrize("missing_target", [0.0, 10.0])
def test_split_learns_missing_direction(missing_target):
    X = np.array([[0.0], [1.0], [2.0], [3.0], [np.nan], [np.nan]])
    y = np.array([0.0, 0.0, 10.0, 10.0, missing_target, missing_target])
    model = stump().fit(X, y)
    assert model.tree_structure()[0][0][:3] == (0, 1.0, missing_target == 0)
    np.testing.assert_allclose(model.predict(X), y)


def test_missing_only_split_and_all_missing_feature():
    X = np.array([[2.0, np.nan], [2.0, np.nan], [np.nan, np.nan], [np.nan, np.nan]])
    model = stump(max_bins=2).fit(X, np.array([1.0, 1.0, 8.0, 8.0]))
    assert model.tree_structure()[0][0][:3] == (0, None, False)
    np.testing.assert_allclose(model.predict([[200, np.nan], [np.nan, -4]]), [1, 8])
    np.testing.assert_allclose(stump().fit(X[:, 1:], [0, 2, 4, 6]).predict(X[:, 1:]), 3)


def test_unseen_missing_uses_larger_child():
    X = np.arange(6, dtype=float).reshape(-1, 1)
    model = stump().fit(X, [1.0, 1.0, 1.0, 1.0, 5.0, 5.0])
    assert model.tree_structure()[0][0][:3] == (0, 3.0, True)
    np.testing.assert_allclose(model.predict([[np.nan]]), [1.0])


def test_byte_capacity_with_a_missing_bucket():
    X = np.append(np.arange(255, dtype=float), np.nan).reshape(-1, 1)
    y = np.zeros(len(X))
    y[-2] = 10
    model = stump(max_bins=256).fit(X, y)
    np.testing.assert_allclose(model.predict([[253], [254], [np.nan]]), [0, 10, 0])


def test_infinity_rejected_without_overwriting_successful_fit():
    X = np.array([[0.0], [1.0], [2.0]])
    model = stump(profile=True).fit(X, [1.0, 1.0, 5.0])
    expected = model.predict(X)
    profile = model.fit_profile
    with pytest.raises(ValueError, match="infinity"):
        model.fit(X * np.array([[1], [np.inf], [1]]), [1.0, 1.0, 5.0])
    with pytest.raises(ValueError, match="infinity"):
        model.predict([[np.inf]])
    np.testing.assert_array_equal(model.predict(X), expected)
    assert model.fit_profile == profile
    model.fit(X, [3.0, 3.0, 3.0])
    assert model.fit_profile["splits"] == 0


@pytest.mark.parametrize("seed", [17, 29, 43])
def test_subtraction_preserves_splits_and_reduces_histogram_work(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(1800, 12))
    y = np.where(X[:, 0] < 0, X[:, 1] * 2, X[:, 2] ** 2)
    X[rng.random(X.shape) < 0.15] = np.nan
    settings = dict(
        n_estimators=14, max_depth=5, max_leaves=20, min_samples_leaf=8, profile=True
    )
    rebuild = HistogramGBDT(histogram_subtraction=False, **settings).fit(X, y)
    subtract = HistogramGBDT(histogram_subtraction=True, **settings).fit(X, y)
    assert subtract.tree_structure() == rebuild.tree_structure()
    np.testing.assert_allclose(
        subtract.predict(X), rebuild.predict(X), atol=1e-10, rtol=1e-10
    )
    old, new = rebuild.fit_profile, subtract.fit_profile
    assert new["histograms_subtracted"] > 0
    assert (
        new["histograms_built"] + new["histograms_subtracted"]
        == old["histograms_built"]
    )
    assert new["histogram_row_feature_updates"] < old["histogram_row_feature_updates"]
    assert new["nodes_scanned"] == old["nodes_scanned"]
    assert (
        new["histogram_ms"] > 0 and new["split_scan_ms"] > 0 and new["binning_ms"] > 0
    )


@pytest.mark.skipif(not HistogramGBDT.parallel_enabled(), reason="requires OpenMP")
def test_parallel_fit_preserves_feature_ties_and_prediction_order():
    rng = np.random.default_rng(17)
    X = rng.normal(size=(8500, 72))
    X[:, 2] = X[:, 0]
    y = 3 * X[:, 0] + np.sin(X[:, 1])
    settings = dict(n_estimators=5, max_bins=128, max_leaves=10)
    serial = HistogramGBDT(n_threads=1, **settings).fit(X, y)
    threaded = HistogramGBDT(n_threads=4, **settings).fit(X, y)
    assert threaded.tree_structure() == serial.tree_structure()
    assert threaded.tree_structure()[0][0][0] == 0
    np.testing.assert_allclose(
        threaded.predict(X), serial.predict(X), atol=1e-10, rtol=1e-10
    )


def test_thread_limits_and_serial_build_contract():
    with pytest.raises(ValueError, match="parameters"):
        HistogramGBDT(n_threads=0)
    if not HistogramGBDT.parallel_enabled():
        with pytest.raises(ValueError, match="OpenMP"):
            HistogramGBDT(n_threads=2)


@pytest.mark.parametrize("seed", [3, 11])
def test_missing_stump_matches_independent_exact_search(seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 7, size=(30, 4)).astype(float)
    X[rng.random(X.shape) < 0.3] = np.nan
    y = rng.normal(size=len(X))
    min_leaf = 3
    model = HistogramGBDT(
        n_estimators=1,
        max_depth=1,
        max_bins=256,
        learning_rate=1,
        min_samples_leaf=min_leaf,
        l2=0,
    ).fit(X, y)

    best_loss = np.square(y - y.mean()).sum()
    for feature in X.T:
        missing = np.isnan(feature)
        for cut in np.unique(feature[~missing]):
            finite_left = feature <= cut
            for left in (finite_left, finite_left | missing):
                if min(left.sum(), (~left).sum()) >= min_leaf:
                    prediction = np.where(left, y[left].mean(), y[~left].mean())
                    best_loss = min(best_loss, np.square(y - prediction).sum())
    np.testing.assert_allclose(np.square(y - model.predict(X)).sum(), best_loss)
