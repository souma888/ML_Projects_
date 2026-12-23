import numpy as np
import pytest

from histgbdt import HistogramGBDT


def test_stump_agrees_with_exhaustive_squared_error_search():
    X = np.array([[0, 3], [2, 2], [1, 0], [3, 1], [5, 5], [4, 4]], dtype=float)
    y = np.array([3, 4, 0, 0, 11, 10], dtype=float)

    candidates = []
    for column in X.T:
        for threshold in np.unique(column)[:-1]:
            left = column <= threshold
            if min(left.sum(), (~left).sum()) < 2:
                continue
            predicted = np.where(left, y[left].mean(), y[~left].mean())
            candidates.append((((y - predicted) ** 2).sum(), predicted))
    _, expected = min(candidates, key=lambda candidate: candidate[0])

    model = HistogramGBDT(
        n_estimators=1,
        max_depth=1,
        max_bins=16,
        min_samples_leaf=2,
        learning_rate=1,
        l2=0,
    )
    np.testing.assert_allclose(model.fit(X, y).predict(X), expected)


def test_two_rounds_use_updated_residuals_and_l2():
    X = np.array([[0], [0], [1], [1]])
    y = np.array([0.0, 0.0, 10.0, 10.0])
    model = HistogramGBDT(
        n_estimators=2,
        max_depth=1,
        learning_rate=0.5,
        min_samples_leaf=2,
        l2=2,
    )
    # Each round removes 1/4 of the remaining residual from these size-2 leaves.
    np.testing.assert_allclose(model.fit(X, y).predict(X), [2.8125] * 2 + [7.1875] * 2)


def test_leaf_budget_splits_the_child_with_more_gain():
    X = np.arange(8).reshape(-1, 1)
    y = np.repeat([0.0, 4.0, 20.0, 28.0], 2)
    model = HistogramGBDT(
        n_estimators=1,
        max_leaves=3,
        max_depth=3,
        max_bins=256,
        learning_rate=1,
        min_samples_leaf=2,
        l2=0,
    )
    np.testing.assert_allclose(model.fit(X, y).predict(X), [2.0] * 4 + [20, 20, 28, 28])


def test_constant_inputs_and_refit():
    X = np.ones((12, 3))
    model = HistogramGBDT(n_estimators=3)
    np.testing.assert_allclose(model.fit(X, np.arange(12)).predict(X), 5.5)
    np.testing.assert_allclose(model.fit(X, np.full(12, -2)).predict(X), -2)
    assert model.predict(X[:0]).shape == (0,)


def test_noncontiguous_inputs_and_boundary():
    X = np.arange(18, dtype=np.float32).reshape(6, 3)[:, ::2]
    y = np.repeat([1.0, 5.0], 3)
    model = HistogramGBDT(
        n_estimators=1,
        max_depth=1,
        learning_rate=1,
        min_samples_leaf=2,
        l2=0,
    ).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y)
    np.testing.assert_allclose(model.predict([[6, 8], [6.1, 8]]), [1, 5])


def test_determinism_and_validation():
    X = np.random.default_rng(4).normal(size=(140, 4))
    y = X[:, 1] ** 2
    first = HistogramGBDT(n_estimators=12)
    second = HistogramGBDT(n_estimators=12)
    with pytest.raises(RuntimeError, match="fit"):
        first.predict(X)
    first.fit(X, y)
    second.fit(X, y)
    np.testing.assert_array_equal(first.predict(X), second.predict(X))
    with pytest.raises(ValueError, match="feature"):
        first.predict(X[:, :2])
    with pytest.raises(ValueError, match="finite"):
        first.fit(X, y * np.nan)
    np.testing.assert_array_equal(first.predict(X), second.predict(X))
    with pytest.raises(ValueError, match="expected"):
        first.fit(X, y[:-1])
    with pytest.raises(ValueError, match="parameters"):
        HistogramGBDT(max_bins=257)


def test_highest_byte_bin_stays_on_right_of_last_cut():
    X = np.arange(256).reshape(-1, 1)
    y = np.zeros(256)
    y[-1] = 30
    model = HistogramGBDT(
        n_estimators=1,
        max_bins=256,
        max_depth=1,
        learning_rate=1,
        min_samples_leaf=1,
        l2=0,
    )
    model.fit(X, y)
    np.testing.assert_allclose(model.predict([[254.0], [254.5], [255.0]]), [0, 30, 30])
