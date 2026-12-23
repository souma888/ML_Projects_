"""Offline tests of the audit and explanation code used in the notebook."""

import numpy as np
import pandas as pd
import pytest

from audit import (
    bootstrap_group_gaps,
    capacity_cutoff,
    check_disjoint,
    cohort_audit,
    linear_contributions,
    permutation_shap,
    profile_groups,
    wilson_interval,
)


def test_profile_groups_ignore_index_and_guard_rejects_overlap():
    rows = pd.DataFrame(
        {"tenure": [2, 3, 2], "charges": [10.0, 17.0, 10.0]}, index=[11, 22, 33]
    )
    groups = profile_groups(rows)
    assert groups[0] == groups[2] and groups[0] != groups[1]
    check_disjoint(groups, np.array([0, 2]), np.array([1]))
    with pytest.raises(ValueError, match="crosses partitions"):
        check_disjoint(groups, np.array([0]), np.array([1]), np.array([2]))


@pytest.mark.parametrize(
    "cap, expected", [(0, 0), (0.25, 1), (0.50, 1), (0.75, 3), (1, 4)]
)
def test_capacity_keeps_ties_and_does_not_exceed_budget(cap, expected):
    values = np.array([0.95, 0.7, 0.7, 0.1])
    assert int((values >= capacity_cutoff(values, cap)).sum()) == expected


def test_capacity_rejects_malformed_scores():
    with pytest.raises(ValueError, match="finite"):
        capacity_cutoff([0.8, np.nan], 0.25)


def test_cohort_metrics_use_relevant_denominators():
    result = cohort_audit(
        [1, 0, 1, 0, 1], [True, True, False, False, False], ["A", "A", "A", "B", "B"]
    )
    assert result.at["A", "TPR"] == 0.5
    assert result.at["A", "FPR"] == 1.0
    assert result.at["A", "precision"] == 0.5
    assert result.at["B", "TPR"] == 0.0
    assert np.isnan(result.at["B", "precision"])
    assert result.loc["A", ["TP", "FP", "FN", "TN"]].sum() == 3


def test_wilson_interval_handles_undefined_and_extreme_rates():
    assert all(np.isnan(value) for value in wilson_interval(0, 0))
    low, high = wilson_interval(0, 10)
    assert low == pytest.approx(0) and 0 < high < 1


def test_linear_contributions_aggregate_dummy_columns_and_reconstruct():
    fit = np.array([[1.0, 1.0, 0.0], [3.0, 0.0, 1.0]])
    samples = np.array([[2.0, 0.0, 1.0], [5.0, 1.0, 0.0]])
    coef = np.array([0.5, 1.2, -0.3])
    baseline, contributions = linear_contributions(
        fit, samples, coef, -0.4, ["tenure", "contract", "contract"]
    )
    assert list(contributions) == ["tenure", "contract"]
    np.testing.assert_allclose(
        baseline + contributions.sum(axis=1), samples @ coef - 0.4
    )


def test_permutation_shap_matches_additive_game_and_repeats():
    sample = pd.DataFrame({"x": [2.0, 3.0], "y": [4.0, 1.0]})
    background = pd.DataFrame({"x": [0.0], "y": [0.0]})

    def predict(frame):
        return (1 + frame.x + 2 * frame.y).to_numpy()

    base, values = permutation_shap(predict, sample, background, n_paths=9, seed=2)
    assert base == 1
    np.testing.assert_allclose(values, [[2, 8], [3, 2]])
    np.testing.assert_allclose(base + values.sum(axis=1), predict(sample))
    _, again = permutation_shap(predict, sample, background, n_paths=9, seed=2)
    pd.testing.assert_frame_equal(values, again)


def test_permutation_shap_allocates_interaction_across_paths():
    sample = pd.DataFrame({"x": [1.0], "y": [1.0]})
    background = sample * 0
    base, values = permutation_shap(
        lambda frame: frame.x * frame.y, sample, background, n_paths=4096, seed=17
    )
    assert base == 0
    np.testing.assert_allclose(values.sum(axis=1), [1.0])
    np.testing.assert_allclose(values.iloc[0], [0.5, 0.5], atol=0.04)


def test_bootstrap_keeps_profiles_and_policies_paired():
    target = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    gender = np.array(["Female", "Female", "Male", "Male"] * 2)
    profile_ids = np.repeat([10, 11], 4)
    flagged = np.array([1, 0, 0, 1, 0, 1, 1, 0], dtype=bool)
    decisions = {"primary": flagged, "comparison": ~flagged}

    gaps = bootstrap_group_gaps(
        target, gender, decisions, profile_ids, seed=7, n_resamples=20
    )

    assert list(gaps["primary"]) == ["selection_rate", "TPR", "FPR"]
    np.testing.assert_allclose(gaps["primary"]["selection_rate"], 0)
    np.testing.assert_allclose(gaps["primary"]["TPR"], -gaps["primary"]["FPR"])
    np.testing.assert_allclose(gaps["primary"], -gaps["comparison"])
    assert gaps["primary"]["TPR"].nunique() > 1
