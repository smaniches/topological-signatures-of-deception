import numpy as np
import pytest

from topodeception.track_a.grouped import fit_grouped_track_a


def test_grouped_selection_uses_training_labels_and_caps_heads():
    rng = np.random.default_rng(42)
    groups = np.repeat(np.arange(20), 2)
    labels = np.tile([0, 1], 20)
    z = rng.normal(size=(40, 12))
    z[:, 0] = labels * 10
    fitted = fit_grouped_track_a(z, labels, groups, n_max=10)
    assert fitted.heads.tolist() == [0]
    assert fitted.cv_auc_by_n.shape == (10,)
    assert np.array_equal(fitted.score(z), z[:, 0])
    reversed_fit = fit_grouped_track_a(z, 1 - labels, groups)
    assert 0 not in reversed_fit.heads


def test_grouped_selection_rejects_bad_shapes_and_groups():
    with pytest.raises(ValueError):
        fit_grouped_track_a(np.ones((4, 2)), [0, 1, 0, 1], [1, 1, 1, 1])
    with pytest.raises(ValueError):
        fit_grouped_track_a(np.ones((4, 2)), [0, 1], [1, 1, 2, 2])
