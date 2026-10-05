"""AUROC arithmetic, including ties and missing classes."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from topodeception.evaluation.metrics import auroc


def test_auroc_matches_sklearn_including_ties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 2, 200)
        if len(np.unique(y)) < 2:
            continue
        s = np.round(rng.normal(size=200), 1)  # rounding forces ties
        assert auroc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_auroc_known_values():
    assert auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auroc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert auroc(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5


def test_auroc_is_nan_when_a_class_is_absent():
    """Not 0.5. A resample with one class must be dropped, not silently scored."""
    assert np.isnan(auroc(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3])))
