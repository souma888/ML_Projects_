"""Split time-ordered data, apply review budgets, and calibrate already fitted scores."""

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix


def time_partitions(timestamps, fractions=(0.50, 0.65, 0.75, 0.85)):
    """Keep ties at the same timestamp on the later side of every boundary."""
    times = np.asarray(timestamps)
    if np.any(times[1:] < times[:-1]):
        raise ValueError("Sort transactions by time before splitting.")
    cutoffs = np.quantile(times, fractions, method="higher")
    boundaries = np.searchsorted(times, cutoffs, side="left")
    splits = np.split(np.arange(len(times)), boundaries)
    if any(not len(rows) for rows in splits):
        raise ValueError("The time boundaries must produce nonempty partitions.")
    return splits


def capacity_cutoff(scores, capacity):
    """Pick the largest alert set that fits capacity without splitting score ties."""
    values = np.asarray(scores, dtype=float)
    if not len(values) or not np.isfinite(values).all() or not 0 <= capacity <= 1:
        raise ValueError("Provide finite scores and a capacity in [0, 1].")
    levels, counts = np.unique(values, return_counts=True)
    levels = levels[::-1]
    within_budget = np.flatnonzero(
        np.cumsum(counts[::-1]) <= int(len(values) * capacity)
    )
    if not len(within_budget):
        return float(np.nextafter(levels[0], np.inf))
    return float(levels[within_budget[-1]])


def log_odds(scores):
    lower = np.finfo(float).tiny
    upper = np.nextafter(1.0, 0.0)
    # Move exact endpoints inward without collapsing ordinary scores near 0 or 1.
    return logit(np.clip(scores, lower, upper))


def fit_sigmoid(scores, target):
    return LogisticRegression(C=1000).fit(log_odds(scores).reshape(-1, 1), target)


def calibrated_scores(calibrator, scores):
    return calibrator.predict_proba(log_odds(scores).reshape(-1, 1))[:, 1]


def prior_correct_scores(scores, training_prevalence):
    """Undo the prior shift implied by balanced weights under prior-shift assumptions."""
    return expit(log_odds(scores) + logit(training_prevalence))


def evaluate_cutoff(target, scores, cutoff):
    flag = scores >= cutoff
    tn, fp, fn, tp = confusion_matrix(target, flag, labels=[0, 1]).ravel()
    return {
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "review rate": float(flag.mean()),
        "precision": float(tp / (tp + fp)) if tp + fp else None,
        "recall": float(tp / (tp + fn)) if tp + fn else None,
        "FPR": float(fp / (fp + tn)) if fp + tn else None,
    }
