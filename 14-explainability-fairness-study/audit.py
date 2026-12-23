"""Split checks, review policies, and attribution routines used in the churn audit."""

import numpy as np
import pandas as pd


def profile_groups(features: pd.DataFrame) -> np.ndarray:
    """Fingerprint features independently of row index and audit labels."""
    return pd.util.hash_pandas_object(features, index=False).to_numpy()


def check_disjoint(groups: np.ndarray, *splits: np.ndarray) -> None:
    seen_profiles = set()
    for split in splits:
        split_profiles = set(groups[split])
        if seen_profiles & split_profiles:
            raise ValueError("An exact customer profile crosses partitions.")
        seen_profiles.update(split_profiles)


def capacity_cutoff(scores, capacity: float) -> float:
    """Use the largest whole score-tie block the review budget allows."""
    values = np.asarray(scores, dtype=float)
    if values.size == 0 or not np.isfinite(values).all() or not 0 <= capacity <= 1:
        raise ValueError("Provide finite scores and a capacity in [0, 1].")
    levels, counts = np.unique(values, return_counts=True)
    levels = levels[::-1]
    counts = counts[::-1]
    budget = int(values.size * capacity)
    eligible = np.flatnonzero(np.cumsum(counts) <= budget)
    if eligible.size == 0:
        return float(np.nextafter(levels[0], np.inf))
    return float(levels[eligible[-1]])


def rate(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def wilson_interval(success, total):
    if not total:
        return np.nan, np.nan
    z = 1.959963984540054
    p = success / total
    scale = 1 + z * z / total
    midpoint = (p + z * z / (2 * total)) / scale
    radius = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return max(0.0, midpoint - radius), min(1.0, midpoint + radius)


def cohort_audit(target, flagged, cohorts) -> pd.DataFrame:
    """Measure action and error rates with their own denominators."""
    labels = np.asarray(target, dtype=bool)
    decisions = np.asarray(flagged, dtype=bool)
    cohort_names = np.asarray(cohorts)
    if not (len(labels) == len(decisions) == len(cohort_names)):
        raise ValueError(
            "Labels, decisions, and cohort values must have the same length."
        )
    rows = []
    for label in np.unique(cohort_names):
        selected = cohort_names == label
        actual = labels[selected]
        alert = decisions[selected]
        positive = int(actual.sum())
        negative = len(actual) - positive
        alerts = int(alert.sum())
        tp = int((actual & alert).sum())
        fp = int((~actual & alert).sum())
        tpr_low, tpr_high = wilson_interval(tp, positive)
        fpr_low, fpr_high = wilson_interval(fp, negative)
        rows.append(
            {
                "cohort": label,
                "n": len(actual),
                "positives": positive,
                "negatives": negative,
                "alerts": alerts,
                "TP": tp,
                "FP": fp,
                "FN": positive - tp,
                "TN": negative - fp,
                "prevalence": rate(positive, len(actual)),
                "selection_rate": rate(alerts, len(actual)),
                "TPR": rate(tp, positive),
                "FPR": rate(fp, negative),
                "precision": rate(tp, alerts),
                "TPR low": tpr_low,
                "TPR high": tpr_high,
                "FPR low": fpr_low,
                "FPR high": fpr_high,
            }
        )
    return pd.DataFrame(rows).set_index("cohort")


def bootstrap_group_gaps(
    target, gender, decisions, profile_ids, *, seed, n_resamples=1600
):
    """Resample whole profiles and return paired Female-minus-Male rate gaps."""
    _, profile_index = np.unique(profile_ids, return_inverse=True)
    n_profiles = int(profile_index.max() + 1)
    profile_weights = np.random.default_rng(seed).multinomial(
        n_profiles, np.full(n_profiles, 1 / n_profiles), size=n_resamples
    )

    def sampled_rate(flagged, eligible):
        eligible_by_profile = np.bincount(
            profile_index, weights=eligible, minlength=n_profiles
        )
        flagged_by_profile = np.bincount(
            profile_index, weights=flagged & eligible, minlength=n_profiles
        )
        numerator = profile_weights @ flagged_by_profile
        denominator = profile_weights @ eligible_by_profile
        return np.divide(
            numerator,
            denominator,
            out=np.full(n_resamples, np.nan),
            where=denominator > 0,
        )

    positive = np.asarray(target, dtype=bool)
    female = np.asarray(gender) == "Female"
    male = np.asarray(gender) == "Male"
    cohorts_by_rate = {
        "selection_rate": (female, male),
        "TPR": (female & positive, male & positive),
        "FPR": (female & ~positive, male & ~positive),
    }
    return {
        name: pd.DataFrame(
            {
                metric: sampled_rate(flagged, female_rows)
                - sampled_rate(flagged, male_rows)
                for metric, (female_rows, male_rows) in cohorts_by_rate.items()
            }
        )
        for name, flagged in decisions.items()
    }


def linear_contributions(fit_matrix, evaluation_matrix, coefs, intercept, source_names):
    """Interventional SHAP for a linear score, aggregated to original fields."""
    background = np.asarray(fit_matrix).mean(axis=0)
    coefficients = np.asarray(coefs).ravel()
    values = (np.asarray(evaluation_matrix) - background) * coefficients
    encoded = pd.DataFrame(values, columns=source_names)
    grouped = encoded.T.groupby(level=0, sort=False).sum().T
    reference = float(intercept + background @ coefficients)
    return reference, grouped


def permutation_shap(
    predict, samples: pd.DataFrame, background: pd.DataFrame, *, n_paths: int, seed: int
) -> tuple[float, pd.DataFrame]:
    """Estimate interventional Shapley values by averaging random feature paths.

    Each path starts at one training background row and substitutes the sample's
    raw fields. Its increments telescope to the prediction minus the reference.
    """
    if (
        n_paths < 1
        or background.empty
        or not samples.columns.equals(background.columns)
    ):
        raise ValueError(
            "Use matching raw feature columns, a background, and at least one path."
        )
    rng = np.random.default_rng(seed)
    features = samples.columns
    contributions = np.zeros((len(samples), len(features)))
    reference_total = 0.0
    for _ in range(n_paths):
        reference_row = background.iloc[[rng.integers(len(background))]]
        current = reference_row.loc[
            reference_row.index.repeat(len(samples))
        ].reset_index(drop=True)
        steps = [current.copy()]
        order = rng.permutation(len(features))
        for column_index in order:
            field = features[column_index]
            current[field] = samples[field].to_numpy()
            steps.append(current.copy())
        path_rows = pd.concat(steps, ignore_index=True)
        path_scores = np.asarray(predict(path_rows)).reshape(len(steps), len(samples))
        contributions[:, order] += np.diff(path_scores, axis=0).T
        reference_total += float(path_scores[0, 0])

    mean_contributions = pd.DataFrame(
        contributions / n_paths, columns=features, index=samples.index
    )
    return reference_total / n_paths, mean_contributions
