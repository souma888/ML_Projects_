"""Loss summaries, split-conformal radii, and paired regression comparisons."""

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_metrics(target, prediction):
    residuals = np.asarray(target) - np.asarray(prediction)
    return {
        "MAE": float(mean_absolute_error(target, prediction)),
        "RMSE": float(root_mean_squared_error(target, prediction)),
        "median absolute error": float(np.median(np.abs(residuals))),
        "mean residual": float(residuals.mean()),
        "R2": float(r2_score(target, prediction)),
    }


def conformal_radius(target, prediction, alpha):
    """Use the finite-sample empirical order statistic of calibration residuals."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    residuals = np.abs(np.asarray(target) - np.asarray(prediction))
    if residuals.ndim != 1 or residuals.size == 0 or not np.isfinite(residuals).all():
        raise ValueError("Supply finite calibration residuals.")
    rank = int(np.ceil((len(residuals) + 1) * (1 - alpha)))
    if rank > len(residuals):
        return float("inf")
    return float(np.partition(residuals, rank - 1)[rank - 1])


def paired_rmse_gain(target, prediction, baseline, *, seed, n_repeats=1000):
    """Resample the same holdout rows for the two fitted predictors."""
    target = np.asarray(target)
    model_errors = (target - prediction) ** 2
    baseline_errors = (target - baseline) ** 2
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(target), size=(n_repeats, len(target)))
    gains = np.sqrt(baseline_errors[draw].mean(axis=1))
    gains -= np.sqrt(model_errors[draw].mean(axis=1))
    return np.quantile(gains, [0.025, 0.975])
