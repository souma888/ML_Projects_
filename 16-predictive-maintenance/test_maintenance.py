import numpy as np
import pandas as pd
import pytest
from maintenance import (
    choose_threshold,
    first_alerts,
    paired_useful_interval,
    sensor_features,
    summarize,
)


def test_features_are_prefix_invariant_and_start_after_warmup():
    rows = pd.DataFrame(
        {
            "engine": [1] * 5 + [2] * 5,
            "cycle": list(range(1, 6)) * 2,
            "s": [1, 2, 3, 4, 5, 100, 101, 102, 103, 104],
        }
    )
    full = sensor_features(rows, ["s"], window=3)
    prefix = sensor_features(rows.loc[rows.cycle.le(4)], ["s"], window=3)
    pd.testing.assert_frame_equal(full.loc[prefix.index], prefix)
    assert full.index.tolist() == [2, 3, 4, 7, 8, 9]
    assert full.loc[7, "s_mean"] == 101


def example_scores():
    return pd.DataFrame(
        {
            "engine": np.repeat([1, 2, 3], 4),
            "cycle": [1, 2, 3, 4] * 3,
            "rul": [40, 20, 10, 3] * 3,
            "score": [0.9, 0.95, 0.98, 0.99, 0.3, 0.7, 0.8, 0.85, 0.1, 0.2, 0.25, 0.9],
        }
    )


def test_first_alert_latches_even_if_a_useful_alert_would_follow():
    runs = first_alerts(example_scores(), 0.7, horizon=30, minimum_lead=5)
    assert runs.status.tolist() == ["premature", "useful", "late"]
    assert runs.loc[1, "rul"] == 40


def test_persistence_does_not_cross_engine_boundary():
    runs = first_alerts(example_scores(), 0.7, horizon=30, minimum_lead=5, streak=2)
    assert runs.status.tolist() == ["useful", "useful", "no alert"]
    assert runs.loc[2, "cycle"] == 3


def test_budget_is_checked_per_engine():
    scored = example_scores()
    cutoff = choose_threshold(scored, budget=0.0, horizon=30, minimum_lead=5)
    summary = summarize(first_alerts(scored, cutoff, horizon=30, minimum_lead=5))
    assert cutoff == pytest.approx(0.98)
    assert summary["premature"] == 0
    assert summary["useful"] == 1


def test_censored_trace_without_warning_window_is_distinguished():
    scored = example_scores().iloc[:1]
    runs = first_alerts(scored, 0.95, horizon=30, minimum_lead=5)
    assert not runs.loc[1, "opportunity"]
    assert runs.loc[1, "status"] == "no alert"


def test_paired_difference_is_zero_for_same_policy():
    runs = first_alerts(example_scores(), 0.7, 30, 5)
    assert paired_useful_interval(runs, runs, 42) == [0, 0]
