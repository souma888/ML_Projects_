"""Search tabular classifiers with nested cross-validation and a locked holdout."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


def example_dataset():
    return load_wine(as_frame=True, return_X_y=True)


def preprocessing():
    numeric = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent", keep_empty_features=True),
        OneHotEncoder(handle_unknown="ignore"),
    )
    return ColumnTransformer(
        [
            ("numbers", numeric, make_column_selector(dtype_include=np.number)),
            ("categories", categorical, make_column_selector(dtype_exclude=np.number)),
        ]
    )


def make_classifier(estimator):
    return Pipeline([("prepare", preprocessing()), ("model", estimator)])


def candidate_grid(seed, budget):
    logistic_values = [1.0] if budget == "quick" else [0.1, 1.0, 10.0]
    svm_values = [1.0] if budget == "quick" else [1.0, 5.0]
    forest_leaves = [4] if budget == "quick" else [1, 4, 12]
    return [
        {"model": [DummyClassifier()], "model__strategy": ["most_frequent"]},
        {"model": [LogisticRegression(max_iter=1500)], "model__C": logistic_values},
        {"model": [SVC()], "model__C": svm_values, "model__gamma": ["scale"]},
        {
            "model": [RandomForestClassifier(n_estimators=60, random_state=seed)],
            "model__min_samples_leaf": forest_leaves,
        },
    ]


def complete_folds(y, groups, seed, max_splits):
    """Find shared folds with every class on both sides."""
    labels = set(y)
    limit = min(max_splits, int(y.value_counts().min()))
    rows = np.arange(len(y))
    for size in range(limit, 1, -1):
        if groups is None:
            cv = StratifiedKFold(size, shuffle=True, random_state=seed)
            splits = list(cv.split(rows, y))
        else:
            cv = StratifiedGroupKFold(size, shuffle=True, random_state=seed)
            splits = list(cv.split(rows, y, groups))
        if all(
            set(y.iloc[a]) == labels and set(y.iloc[b]) == labels for a, b in splits
        ):
            return splits
    raise ValueError(
        "Cannot make class-complete folds. Provide more examples or groups per class."
    )


def holdout_split(y, groups, seed):
    if groups is None:
        test_size = max(y.nunique(), int(np.ceil(len(y) * 0.23)))
        fit, test = train_test_split(
            np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed
        )
        if (
            y.iloc[fit].nunique() != y.nunique()
            or y.iloc[test].nunique() != y.nunique()
        ):
            raise ValueError(
                "Some labels are absent from the holdout. Supply more examples."
            )
        return fit, test
    return complete_folds(y, groups, seed, max_splits=4)[0]


def run_search(X, y, cv, seed, budget):
    search = GridSearchCV(
        make_classifier(DummyClassifier()),
        candidate_grid(seed, budget),
        cv=cv,
        scoring="f1_macro",
        error_score="raise",
    )
    return search.fit(X, y)


def macro_f1(y, predictions):
    return float(f1_score(y, predictions, average="macro", zero_division=0))


def compare_models(X, y, *, groups=None, seed=42, budget="standard"):
    """Evaluate the search procedure and refit its winner on development rows."""
    if budget not in {"quick", "standard"}:
        raise ValueError("Budget must be quick or standard.")
    if not X.columns.is_unique or X.shape[1] == 0 or y.isna().any():
        raise ValueError(
            "Use unique feature names and a target without missing values."
        )
    if len(X) != len(y) or X.empty:
        raise ValueError(
            "Features and target must contain the same nonzero number of rows."
        )
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    counts = y.value_counts()
    if len(counts) < 2 or counts.min() < 5:
        raise ValueError(
            "Classification requires at least two classes and five rows per class."
        )

    profiles = pd.util.hash_pandas_object(X, index=False).to_numpy()
    if groups is not None:
        groups = np.asarray(groups)
        if groups.ndim != 1 or len(groups) != len(X) or pd.isna(groups).any():
            raise ValueError("Provide one nonmissing group value per row.")
        split_strategy = "provided groups"
    elif np.unique(profiles).size < len(profiles):
        groups = profiles
        split_strategy = "identical feature profiles"
    else:
        split_strategy = "independent rows"

    fit, test = holdout_split(y, groups, seed)
    X_dev, X_test = X.iloc[fit], X.iloc[test]
    y_dev, y_test = y.iloc[fit], y.iloc[test]
    dev_groups = None if groups is None else groups[fit]
    outer = complete_folds(y_dev, dev_groups, seed + 1, max_splits=3)
    nested_rows = []
    for fold, (train, valid) in enumerate(outer, start=1):
        inner_groups = None if dev_groups is None else dev_groups[train]
        cv = complete_folds(y_dev.iloc[train], inner_groups, seed + 10 + fold, 3)
        search = run_search(X_dev.iloc[train], y_dev.iloc[train], cv, seed, budget)
        simple = make_classifier(LogisticRegression(max_iter=1500)).fit(
            X_dev.iloc[train], y_dev.iloc[train]
        )
        predictions = search.predict(X_dev.iloc[valid])
        nested_rows.append(
            {
                "fold": fold,
                "validation rows": len(valid),
                "selected model": type(search.best_estimator_["model"]).__name__,
                "best inner macro F1": float(search.best_score_),
                "outer macro F1": macro_f1(y_dev.iloc[valid], predictions),
                "simple outer macro F1": macro_f1(
                    y_dev.iloc[valid], simple.predict(X_dev.iloc[valid])
                ),
            }
        )

    cv = complete_folds(y_dev, dev_groups, seed + 25, max_splits=3)
    start = perf_counter()
    search = run_search(X_dev, y_dev, cv, seed, budget)
    elapsed = perf_counter() - start
    estimator = search.best_estimator_
    names = {
        DummyClassifier: "majority",
        LogisticRegression: "logistic",
        SVC: "RBF SVM",
        RandomForestClassifier: "forest",
    }
    rows = []
    for idx, params in enumerate(search.cv_results_["params"]):
        rows.append(
            {
                "model": names[type(params["model"])],
                "CV macro F1": float(search.cv_results_["mean_test_score"][idx]),
                "fold SD": float(search.cv_results_["std_test_score"][idx]),
                "mean fit seconds": float(search.cv_results_["mean_fit_time"][idx]),
                "parameters": {
                    k.removeprefix("model__"): v
                    for k, v in params.items()
                    if k != "model"
                },
            }
        )
    leaderboard = pd.DataFrame(rows).sort_values(
        "CV macro F1", ascending=False, kind="stable"
    )
    predictions = estimator.predict(X_test)
    majority = DummyClassifier(strategy="most_frequent").fit(X_dev, y_dev)
    linear = make_classifier(LogisticRegression(max_iter=1500)).fit(X_dev, y_dev)
    outer_scores = pd.DataFrame(nested_rows)
    nested = outer_scores["outer macro F1"]
    metrics = {
        "split_strategy": split_strategy,
        "budget": budget,
        "fit_rows": len(fit),
        "test_rows": len(test),
        "candidate_count": len(rows),
        "outer_macro_f1": float(nested.mean()),
        "outer_fold_sd": float(nested.std()),
        "best_fit_cv_macro_f1": float(search.best_score_),
        "test_macro_f1": macro_f1(y_test, predictions),
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "baseline_macro_f1": macro_f1(y_test, majority.predict(X_test)),
        "linear_macro_f1": macro_f1(y_test, linear.predict(X_test)),
        "shared_holdout_profiles": int(
            np.intersect1d(profiles[fit], profiles[test]).size
        ),
    }
    return {
        "leaderboard": leaderboard,
        "nested_folds": outer_scores,
        "winner": names[type(estimator["model"])],
        "estimator": estimator,
        "metrics": metrics,
        "truth": y_test,
        "test_features": X_test,
        "predictions": predictions,
        "fit_indices": fit,
        "test_indices": test,
        "search_seconds": elapsed,
    }


def write_run(result, output_dir, columns):
    output_dir.mkdir(exist_ok=True, parents=True)
    result["leaderboard"].to_csv(output_dir / "leaderboard.csv", index=False)
    result["nested_folds"].to_csv(output_dir / "nested-cv.csv", index=False)
    report = classification_report(
        result["truth"], result["predictions"], output_dict=True, zero_division=0
    )
    pd.DataFrame(report).T.to_csv(output_dir / "classification-report.csv")
    metrics = {"winner": result["winner"], **result["metrics"]}
    (output_dir / "test-metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    path = output_dir / "model.joblib"
    joblib.dump({"model": result["estimator"], "columns": columns}, path, compress=3)
    saved = joblib.load(path)
    scores = saved["model"].predict(result["test_features"][saved["columns"]])
    np.testing.assert_array_equal(scores, result["predictions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=Path, help="Labeled CSV. Defaults to the bundled wine data."
    )
    parser.add_argument("--target", help="Target column for --csv.")
    parser.add_argument(
        "--groups", help="Optional group column, excluded from model inputs."
    )
    parser.add_argument("--budget", choices=["quick", "standard"], default="standard")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        groups = None
        if args.csv:
            if not args.target:
                raise ValueError("--target is required with --csv.")
            if args.target == args.groups:
                raise ValueError("The group column must differ from the target.")
            data = pd.read_csv(args.csv)
            remove = [args.target]
            if args.groups:
                remove.append(args.groups)
            absent = [column for column in remove if column not in data]
            if absent:
                raise ValueError(f"Missing CSV columns: {', '.join(absent)}")
            X, y = data.drop(columns=remove), data[args.target]
            if args.groups:
                groups = data[args.groups]
        elif args.target or args.groups:
            raise ValueError("--target and --groups require --csv.")
        else:
            X, y = example_dataset()
        result = compare_models(X, y, groups=groups, seed=args.seed, budget=args.budget)
        write_run(result, args.output_dir, X.columns.tolist())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    metrics = result["metrics"]
    print(f"Selected {result['winner']} ({metrics['candidate_count']} candidates)")
    print(f"Nested macro F1: {metrics['outer_macro_f1']:.3f}")
    print(f"Holdout macro F1: {metrics['test_macro_f1']:.3f}")
    print(f"Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
