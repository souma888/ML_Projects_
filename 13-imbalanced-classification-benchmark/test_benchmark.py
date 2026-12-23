import joblib
import numpy as np
import pytest

from benchmark import (
    calibrated_scores,
    capacity_cutoff,
    evaluate_cutoff,
    fit_sigmoid,
    log_odds,
    prior_correct_scores,
    time_partitions,
)


def test_time_split_keeps_tied_timestamps_together():
    times = np.repeat(np.arange(20), 3)
    splits = time_partitions(times)
    np.testing.assert_array_equal(np.concatenate(splits), np.arange(len(times)))
    for left, right in zip(splits, splits[1:]):
        assert times[left[-1]] < times[right[0]]


def test_time_split_rejects_unsorted_rows():
    with pytest.raises(ValueError, match="Sort"):
        time_partitions([0, 2, 1])


@pytest.mark.parametrize(
    "budget,count", [(0, 0), (0.25, 1), (0.5, 1), (0.75, 3), (1, 4)]
)
def test_review_budget_never_splits_ties(budget, count):
    scores = np.array([0.9, 0.7, 0.7, 0.1])
    assert int((scores >= capacity_cutoff(scores, budget)).sum()) == count


def test_barely_a_positive_budget_can_leave_precision_undefined():
    result = evaluate_cutoff(np.array([0, 1, 1]), np.array([0.6, 0.9, 0.1]), cutoff=1.0)
    assert result["precision"] is None
    assert result["TP"] == 0
    assert result["FN"] == 2
    assert result["recall"] == 0


def test_prior_correction_maps_balanced_odds_to_original_prior():
    corrected = prior_correct_scores(np.array([0.2, 0.5, 0.8]), 0.03)
    assert corrected[1] == pytest.approx(0.03)
    assert np.all(np.diff(corrected) > 0)


def test_sigmoid_has_same_scores_after_reload(tmp_path):
    scores = np.linspace(0.02, 0.98, 20)
    truth = np.repeat([0, 1], 10)
    calibration = fit_sigmoid(scores, truth)
    fitted = calibrated_scores(calibration, scores)
    assert calibration.coef_[0, 0] > 0
    assert np.all(np.diff(fitted) >= 0)
    path = tmp_path / "calibration.joblib"
    joblib.dump(calibration, path)
    np.testing.assert_allclose(calibrated_scores(joblib.load(path), scores), fitted)


def test_log_odds_preserves_distinct_scores_near_one():
    scores = np.array([0.99999991, 0.99999992, 0.99999999])
    assert np.all(np.diff(log_odds(scores)) > 0)
    assert np.isfinite(log_odds([0, 1])).all()
