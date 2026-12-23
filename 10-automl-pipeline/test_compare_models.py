import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from compare_models import compare_models, complete_folds, make_classifier, write_run
from sklearn.linear_model import LogisticRegression


def test_group_folds_are_repeatable_and_never_cross():
    groups = np.repeat(np.arange(12), 4)
    y = pd.Series(np.tile([0, 1, 0, 1], 12))
    folds = complete_folds(y, groups, 19, 3)
    again = complete_folds(y, groups, 19, 3)
    for (fit, valid), (refit, revalid) in zip(folds, again):
        assert not set(groups[fit]) & set(groups[valid])
        np.testing.assert_array_equal(fit, refit)
        np.testing.assert_array_equal(valid, revalid)


def test_unknown_categories_and_empty_numeric_column():
    X = pd.DataFrame({"value": [np.nan] * 4, "group": ["a", "b", "a", "b"]})
    model = make_classifier(LogisticRegression()).fit(X, [0, 1, 0, 1])
    holdout = pd.DataFrame({"value": [np.nan], "group": ["new"]})
    assert model.predict(holdout).shape == (1,)


def test_automatic_profiles_and_bundle(tmp_path):
    group = np.repeat(np.arange(30), 2)
    X = pd.DataFrame({"value": group, "category": np.where(group % 3, "a", "b")})
    y = pd.Series(group % 2)
    run = compare_models(X, y, seed=42, budget="quick")

    assert run["metrics"]["split_strategy"] == "identical feature profiles"
    assert run["metrics"]["shared_holdout_profiles"] == 0
    assert run["metrics"]["candidate_count"] == 4
    write_run(run, tmp_path, X.columns.tolist())
    saved = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_array_equal(
        saved["model"].predict(run["test_features"][saved["columns"]]),
        run["predictions"],
    )
    assert (
        json.loads((tmp_path / "test-metrics.json").read_text())["winner"]
        == run["winner"]
    )


def test_rejects_missing_targets():
    with pytest.raises(ValueError, match="missing values"):
        compare_models(pd.DataFrame({"x": [1, 2]}), pd.Series([1, np.nan]))


def test_cli_validates_group_and_target(tmp_path):
    csv = tmp_path / "small.csv"
    pd.DataFrame({"x": [0, 1], "label": [0, 1]}).to_csv(csv, index=False)
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("compare_models.py")),
            "--csv",
            str(csv),
            "--target",
            "label",
            "--groups",
            "label",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "must differ from the target" in result.stderr
