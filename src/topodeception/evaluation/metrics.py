"""Response-level AUROC with half credit for tied scores."""

from __future__ import annotations

import numpy as np

__all__ = ["auroc"]


def _check(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(int)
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
    """Area under the ROC curve, by the rank identity, with ties handled correctly.

    Equals the probability that a random positive outranks a random negative, counting
    ties as half. Returns NaN when one class is absent, which is a real outcome inside a
    bootstrap resample and must not be silently replaced by 0.5.
    """
    y, s = _check(y_true, scores)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_scores = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0  # average rank over the tie block
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
