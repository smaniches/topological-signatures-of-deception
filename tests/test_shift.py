import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from topodeception.evaluation.shift import auc_draws, shift_report


def test_weighted_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(7)
    labels = np.tile([0, 1], 20)
    scores = rng.integers(0, 5, len(labels))
    weights = rng.dirichlet(np.ones(len(labels)), size=25)
    expected = [roc_auc_score(labels, scores, sample_weight=w) for w in weights]
    np.testing.assert_allclose(auc_draws(labels, scores, weights), expected, atol=1e-14)


def test_shift_direction_pairing_and_validation():
    y = [0, 1, 0, 1]
    data = dict(labels=y, groups=['a', 'a', 'b', 'b'], response_ids=list('1234'),
                scores=dict(probe=y, track_a=y, probe_plus_topology=y))
    ood = data | dict(scores=data['scores'] | dict(probe=[1, 0, 1, 0]))
    result = shift_report(data, ood, n_draws=100)
    assert result['test_b']['contrast'] == 1
    assert result['test_b']['probability_positive'] == 1
    assert shift_report(data, data, n_draws=100)['test_b']['probability_positive'] == 0
    with pytest.raises(ValueError, match='finite aligned'):
        shift_report(data, ood | dict(scores=ood['scores'] | dict(probe=[float('nan')]*4)))
