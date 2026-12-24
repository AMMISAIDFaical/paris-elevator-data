"""Metrics. Names are MLflow-friendly (no spaces)."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


def evaluate(y_true, y_pred, y_score, current_state=None) -> dict[str, float]:
    """Classification metrics; undefined ones (e.g. AUC with one class) are NaN.

    change_accuracy: accuracy on rows whose true label differs from `current_state`,
    the only rows where a forecast can beat persistence.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    both = len(np.unique(y_true)) == 2
    m = {
        "n_rows": float(len(y_true)),
        "n_positive": float(y_true.sum()),
        "positive_rate": float(y_true.mean()) if len(y_true) else math.nan,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred) if both else math.nan,
        "f1_positive": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score) if both else math.nan,
        "pr_auc": average_precision_score(y_true, y_score) if both else math.nan,
    }
    if current_state is not None:
        changed = y_true != np.asarray(current_state).astype(int)
        m["n_changes"] = float(changed.sum())
        m["change_accuracy"] = (float((y_pred[changed] == y_true[changed]).mean())
                                if changed.any() else math.nan)
    return {k: float(v) for k, v in m.items()}


def selection_key(metrics: dict[str, float], primary: tuple[str, ...]) -> tuple[float, ...]:
    """Sort key for model selection: NaN counts as worst."""
    return tuple(-math.inf if math.isnan(metrics.get(k, math.nan)) else metrics[k]
                 for k in primary)
