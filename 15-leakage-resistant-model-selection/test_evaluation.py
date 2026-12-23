"""Small, network-free tests of the experiment code."""

import joblib
import numpy as np
import pandas as pd
import pytest

from evaluation import (
    grouped_cv,
    numeric_preprocessor,
    profile_id,
    reject_overlap,
    require_feature_availability,
    require_label_maturity,
    simple_pipeline,
    threshold_for_fpr,
)


def test_profiles_match_even_with_distinct_indices():
    X = pd.DataFrame({"a": [1, 2, 1], "b": [0.2, 0.3, 0.2]}, index=[4, 8, 15])
    groups = profile_id(X)
    assert groups[0] == groups[2]
    assert groups[0] != groups[1]


def test_reject_overlap_detects_shared_profile_in_distinct_rows():
    groups = np.array([11, 22, 11, 33])
    with pytest.raises(ValueError, match="both partitions"):
        reject_overlap(groups, np.array([0, 1]), np.array([2, 3]))
    reject_overlap(groups, np.array([0, 2]), np.array([1, 3]))


@pytest.mark.parametrize("classification", [False, True])
def test_group_folds_cover_rows_without_overlap_and_repeat(classification):
    X = np.arange(48).reshape(24, 2)
    y = np.repeat([0, 1] * 6, 2)
    groups = np.repeat(np.arange(12), 2)
    first = list(grouped_cv(classification, 3, 42).split(X, y, groups))
    second = list(grouped_cv(classification, 3, 42).split(X, y, groups))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([val for _, val in first])), np.arange(24)
    )
    for (fit, val), (refit, reval) in zip(first, second):
        reject_overlap(groups, fit, val)
        np.testing.assert_array_equal(fit, refit)
        np.testing.assert_array_equal(val, reval)


def test_label_maturity_enforces_start_of_cutoff_boundary():
    require_label_maturity([10, 15, 16], 17)
    with pytest.raises(ValueError, match="label was unavailable"):
        require_label_maturity([10, 17], 17)


def test_feature_availability_checks_each_prediction_timestamp():
    require_feature_availability([12, 17], [13, 17])
    with pytest.raises(ValueError, match="feature value was unavailable"):
        require_feature_availability([12, 18], [13, 17])


@pytest.mark.parametrize("scale", [False, True])
def test_preprocessing_preserves_shape_and_only_learns_on_training_rows(scale):
    fit = pd.DataFrame({"a": [0, 2, np.nan], "b": [3, 3, 3], "empty": [np.nan] * 3})
    val = pd.DataFrame({"a": [1000, np.nan], "b": [np.nan, 4], "empty": [np.nan] * 2})
    transform = numeric_preprocessor(scale=scale).fit(fit)
    transformed = transform.transform(val)
    assert transformed.shape == (2, 3)
    assert np.isfinite(transformed).all()
    assert transformed[1, 0] == pytest.approx(0 if scale else 1)


def test_threshold_picks_maximum_recall_at_budget_and_handles_no_signal():
    cutoff, fpr, recall = threshold_for_fpr(
        [0, 0, 1, 1], [0.55, 0.10, 0.9, 0.7], ceiling=0
    )
    assert cutoff == 0.7 and fpr == 0 and recall == 1
    cutoff, fpr, recall = threshold_for_fpr(
        [0, 0, 1, 1], [0.9, 0.7, 0.5, 0.2], ceiling=0
    )
    assert np.isinf(cutoff) and fpr == 0 and recall == 0


def test_threshold_rejects_invalid_input():
    with pytest.raises(ValueError, match="both binary labels"):
        threshold_for_fpr([1, 1], [0.2, 0.9], ceiling=0.02)


@pytest.mark.parametrize("classification", [False, True])
def test_model_bundle_roundtrip(tmp_path, classification):
    X = pd.DataFrame({"x": np.arange(12, dtype=float), "y": [1, 2] * 6})
    target = np.repeat([0, 1], 6) if classification else X.x * 2.1
    estimator = simple_pipeline(classification).fit(X, target)
    path = tmp_path / "model.joblib"
    joblib.dump({"model": estimator, "columns": X.columns.tolist()}, path)
    new = joblib.load(path)
    np.testing.assert_allclose(
        new["model"].predict(X[new["columns"]]), estimator.predict(X)
    )
