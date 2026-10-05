"""Standalone TOHA mean score with head-count selection inside training groups."""

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from ..evaluation.metrics import auroc


@dataclass(frozen=True)
class GroupedTrackA:
    heads: np.ndarray
    cv_auc_by_n: np.ndarray

    def score(self, normalized_topology):
        return np.asarray(normalized_topology)[:, self.heads].mean(axis=1)


def fit_grouped_track_a(topology, labels, groups, *, n_max=10, n_folds=5, seed=42):
    """Rank by signed class separation, choose N by grouped training CV, then rerank.

    Scores are the unweighted mean normalized divergence, as in TOHA. The caller
    must supply training responses only; this function cannot infer their partition.
    """
    z, y, g = np.asarray(topology, dtype=float), np.asarray(labels), np.asarray(groups)
    if z.ndim != 2 or y.ndim != 1 or g.ndim != 1 or len(z) != len(y) or len(z) != len(g):
        raise ValueError("unaligned response features, labels or groups")
    if not np.isfinite(z).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("finite features and both binary labels required")
    if not 1 <= n_max <= 10 or n_folds < 2 or len(np.unique(g)) < n_folds:
        raise ValueError("invalid head cap or insufficient groups")
    n_max = min(n_max, z.shape[1])
    if not n_max:
        raise ValueError("no topology heads")

    def rank(rows):
        values, target = z[rows], y[rows]
        if set(np.unique(target)) != {0, 1}:
            raise ValueError("each training fold needs both classes")
        delta = values[target == 1].mean(axis=0) - values[target == 0].mean(axis=0)
        return np.argsort(-delta, kind="stable")

    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    cv = []
    for train, test in folds.split(z, y, g):
        heads = rank(train)[:n_max]
        candidates = np.cumsum(z[test][:, heads], axis=1) / np.arange(1, n_max + 1)
        cv.append([auroc(y[test], candidates[:, n]) for n in range(n_max)])
    means = np.mean(cv, axis=0)
    n = int(np.argmax(means)) + 1
    return GroupedTrackA(rank(np.arange(len(y)))[:n], means)
