"""Response-level AUROC with half credit for tied scores."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

__all__ = ["auroc"]


def _check(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError(f"y_true {y.shape} and scores {s.shape} differ in shape")
    if y.ndim != 1:
        raise ValueError(f"expected 1-d arrays, got {y.ndim} dimensions")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores contain NaN or inf")
    bad = set(np.unique(y).tolist()) - {0, 1}
    if bad:
        raise ValueError(f"y_true must be 0/1; found {sorted(bad)}")
    return y, s


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Scikit-learn AUROC with the experiment's binary-label and missing-class policy.

    Equals the probability that a random positive outranks a random negative, counting
    ties as half. Returns NaN when one class is absent, which is a real outcome inside a
    bootstrap resample and must not be silently replaced by 0.5.
    """
    y, s = _check(y_true, scores)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))
