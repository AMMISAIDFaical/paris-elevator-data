"""Candidate models: simple baselines and learned models, all scikit-learn compatible.

Baselines are real estimators so they go through exactly the same evaluation,
MLflow logging, registry and serving path as the learned models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from paris_elev.ml.tasks import Task


class ColumnClassifier(ClassifierMixin, BaseEstimator):
    """Score = one feature column squashed to [0, 1]; no learning.

    column="is_down"                    -> persistence ("status stays as it is now")
    column="past_failures", squash=True -> "equipment that failed before fails again"
    squash maps a count x >= 0 to x / (1 + x), so 1 failure -> 0.5, 3 -> 0.75.
    """

    def __init__(self, column: str = "is_down", squash: bool = False, threshold: float = 0.5):
        self.column = column
        self.squash = squash
        self.threshold = threshold

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict_proba(self, X):
        x = np.asarray(pd.DataFrame(X)[self.column], dtype=float)
        p = np.clip(x / (1.0 + x) if self.squash else x, 0, 1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def candidates(task: Task, seed: int = 0) -> dict[str, BaseEstimator]:
    """Models compared for a task; baselines first (they win ties)."""
    baselines = (
        {"persistence": ColumnClassifier("is_down")} if not task.only_working
        else {"past_failures_heuristic": ColumnClassifier("past_failures", squash=True)}
    )
    learned = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.1, max_iter=200, class_weight="balanced",
            random_state=seed),
    }
    return baselines | learned
