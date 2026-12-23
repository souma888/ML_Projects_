"""Split guards, fold-local preprocessing, and threshold selection for the study."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_curve
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def profile_id(frame: pd.DataFrame) -> np.ndarray:
    """Fingerprint the feature vector, independently of its index or target."""
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


def reject_overlap(groups: np.ndarray, fit: np.ndarray, test: np.ndarray) -> None:
    shared_groups = np.intersect1d(groups[fit], groups[test])
    if shared_groups.size:
        raise ValueError("A feature profile appears in both partitions.")


def require_label_maturity(label_ready, cutoff):
    """At the start of the cutoff week, only earlier label timestamps are valid."""
    if not np.all(np.asarray(label_ready) < cutoff):
        raise ValueError("A training label was unavailable at the cutoff.")


def require_feature_availability(available, predict_at):
    """A feature may be used at the prediction timestamp or earlier."""
    if not np.all(np.asarray(available) <= np.asarray(predict_at)):
        raise ValueError("A feature value was unavailable at prediction time.")


def grouped_cv(classification: bool, n_splits: int, seed: int):
    splitter = StratifiedGroupKFold if classification else GroupKFold
    return splitter(n_splits=n_splits, shuffle=True, random_state=seed)


def numeric_preprocessor(*, scale: bool = True) -> ColumnTransformer:
    """Use the same numeric imputation for linear and tree models."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    transform = make_pipeline(imputer, StandardScaler()) if scale else imputer
    return ColumnTransformer(
        [
            ("numeric", transform, make_column_selector(dtype_include=np.number)),
        ]
    )


def simple_pipeline(classification: bool) -> Pipeline:
    if classification:
        estimator = LogisticRegression(C=1, max_iter=800)
    else:
        estimator = Ridge(alpha=1)
    return Pipeline([("prepare", numeric_preprocessor()), ("estimator", estimator)])


def threshold_for_fpr(target, scores, ceiling: float) -> tuple[float, float, float]:
    """Maximize recall under a training-side false-positive rate budget."""
    if not 0 <= ceiling <= 1 or set(np.unique(target)) != {0, 1}:
        raise ValueError(
            "The ceiling must be in [0, 1] and both binary labels must be present."
        )
    fpr, recall, thresholds = roc_curve(target, scores, drop_intermediate=False)
    within_budget = np.flatnonzero(fpr <= ceiling)
    # ROC thresholds descend, so the first tied recall uses the stricter cutoff.
    best = within_budget[np.argmax(recall[within_budget])]
    return float(thresholds[best]), float(fpr[best]), float(recall[best])
