import numpy as np
import pytest
from regression_metrics import conformal_radius, paired_rmse_gain, regression_metrics


def test_rmse_penalizes_large_errors_and_residual_sign_is_actual_minus_predicted():
    summary = regression_metrics([1, 2, 9], [1, 2, 3])
    assert summary["MAE"] == pytest.approx(2)
    assert summary["RMSE"] == pytest.approx(np.sqrt(12))
    assert summary["mean residual"] == pytest.approx(2)


def test_conformal_radius_uses_finite_sample_rank():
    target = np.arange(1, 10)
    assert conformal_radius(target, np.zeros(9), alpha=0.2) == 8


def test_conformal_radius_is_unbounded_when_rank_cannot_be_estimated():
    assert np.isinf(conformal_radius([1, 2], [0, 0], alpha=0.1))


@pytest.mark.parametrize("alpha", [0, 1, -0.1])
def test_conformal_radius_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="between"):
        conformal_radius([1], [0], alpha=alpha)


def test_paired_bootstrap_uses_identical_draws_for_identical_models():
    target = np.arange(10.0)
    prediction = np.zeros(10)
    interval = paired_rmse_gain(target, prediction, prediction, seed=42)
    np.testing.assert_array_equal(interval, [0, 0])


def test_paired_bootstrap_returns_stable_positive_gain_when_model_is_perfect():
    target = np.arange(1.0, 11.0)
    interval = paired_rmse_gain(target, target, np.zeros(10), seed=42)
    assert interval[0] > 0
    np.testing.assert_array_equal(
        interval, paired_rmse_gain(target, target, np.zeros(10), seed=42)
    )
