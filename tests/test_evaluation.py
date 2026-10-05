"""AUROC arithmetic, including ties and missing classes."""

from __future__ import annotations

import numpy as np
import pytest

from topodeception.evaluation.metrics import auroc


def test_auroc_known_values():
    assert auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auroc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert auroc(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5


@pytest.mark.parametrize("labels", [[0.2, 1.8], [0, 2], [0, np.nan]])
def test_auroc_rejects_invalid_labels_without_coercion(labels):
    with pytest.raises(ValueError, match="0/1"):
        auroc(np.array(labels), np.array([0.0, 1.0]))


def test_auroc_rejects_unaligned_or_nonfinite_scores():
    with pytest.raises(ValueError, match="shape"):
        auroc(np.array([0, 1]), np.array([0.0]))
    with pytest.raises(ValueError, match="NaN or inf"):
        auroc(np.array([0, 1]), np.array([0.0, np.inf]))


def test_auroc_is_nan_when_a_class_is_absent():
    """Not 0.5. A resample with one class must be dropped, not silently scored."""
    assert np.isnan(auroc(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3])))
