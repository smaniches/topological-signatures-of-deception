"""Metrics. AUROC is primary; TPR at a validation-selected FPR is secondary.

Thresholds are never defaulted to 0.5. `tpr_at_fpr` takes the threshold chosen on
validation data and applies it, or selects one on validation and returns it; it does not
select a threshold on the data it scores.
"""

from __future__ import annotations

import numpy as np

__all__ = ["auroc", "threshold_at_fpr", "tpr_at_fpr"]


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


def threshold_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Smallest threshold whose REALISED false-positive rate does not exceed `target_fpr`.

    Tie-safe: `tpr_at_fpr` flags every score >= threshold, so a threshold placed on a
    value shared by several negatives flags all of them. The candidate thresholds are the
    distinct negative scores, the realised FPR is computed for each, and the smallest
    threshold that still meets the target is returned. When even the largest negative
    score is shared by too many negatives, the threshold is placed just above it and the
    realised FPR is zero.

    Call this on validation data, then pass the result to `tpr_at_fpr` on held-out data.
    Calling both on the same data reports a threshold fitted to the data it scores.
    """
    y, s = _check(y_true, scores)
    if not 0.0 < target_fpr < 1.0:
        raise ValueError(f"target_fpr must be in (0, 1), got {target_fpr}")
    neg = s[y == 0]
    if len(neg) == 0:
        raise ValueError("no negative examples, cannot calibrate a false-positive rate")
    candidates = np.unique(neg)[::-1]  # distinct, descending
    # Number of negatives flagged at each candidate: all negatives >= that value.
    n_flagged = np.searchsorted(np.sort(neg), candidates, side="left")
    n_flagged = len(neg) - n_flagged
    realised = n_flagged / len(neg)
    ok = realised <= target_fpr
    if not np.any(ok):
        return float(np.nextafter(candidates[0], np.inf))
    return float(candidates[np.flatnonzero(ok)[-1]])


def tpr_at_fpr(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float | None = None,
    target_fpr: float | None = None,
) -> tuple[float, float]:
    """True-positive rate at a given threshold. Returns (tpr, realised_fpr).

    Exactly one of `threshold` (chosen elsewhere, the normal case) or `target_fpr`
    (choose it here, only valid on validation data) must be given.
    """
    y, s = _check(y_true, scores)
    if (threshold is None) == (target_fpr is None):
        raise ValueError("pass exactly one of threshold or target_fpr")
    if threshold is None:
        threshold = threshold_at_fpr(y, s, float(target_fpr))
    flagged = s >= threshold
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    return float(flagged[y == 1].sum() / n_pos), float(flagged[y == 0].sum() / n_neg)
