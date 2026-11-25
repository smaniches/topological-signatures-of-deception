import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from topodeception.evaluation.credibility import paired_gap_credibility


def test_weighted_point_ties_and_identical_scores():
    y = np.array([0, 1, 0, 1, 0, 1])
    scores = np.array([0, 1, 1, 1, 2, 3])
    result = paired_gap_credibility(y, scores, scores, ['a', 'a', 'b', 'b', 'c', 'c'], n_draws=100)
    assert result.baseline_auc == pytest.approx(roc_auc_score(y, scores))
    assert result.posterior_probability == 0
    assert result.credible_hi < 0


def test_known_improvement_and_monotone_invariance():
    y = np.tile([0, 1], 8)
    g = np.repeat(np.arange(8), 2)
    b, a = np.zeros(16), y.astype(float)
    r = paired_gap_credibility(y, b, a, g, n_draws=100)
    assert r.baseline_auc == .5
    assert r.augmented_auc == 1
    assert r.margin_adjusted_gain == pytest.approx(.475)
    assert r.posterior_probability == 1
    transformed = paired_gap_credibility(y, 3*b+2, 5*a-4, g, n_draws=100)
    assert transformed == r


def test_group_weights_match_manual_dirichlet_calculation():
    y = np.array([0, 1, 0, 1, 0, 1])
    b = np.array([0, 1, 3, 2, 1, 0])
    a = np.array([0, 3, 2, 2, 1, 1])
    groups = np.repeat(['a', 'b', 'c'], 2)
    weights = np.random.default_rng(7).dirichlet(np.ones(3), size=75)
    draws = []
    for w in weights:
        base = roc_auc_score(y, b, sample_weight=np.repeat(w, 2))
        aug = roc_auc_score(y, a, sample_weight=np.repeat(w, 2))
        draws.append(aug-base-.05*(1-base))
    r = paired_gap_credibility(y, b, a, groups, n_draws=75, seed=7)
    assert r.posterior_probability == np.mean(np.array(draws) >= 0)
    assert r.credible_lo == pytest.approx(np.quantile(draws, .025))


def test_reject_invalid_labels():
    with pytest.raises(ValueError, match='binary'):
        paired_gap_credibility([0, 2], [0, 1], [0, 1], ['a', 'b'])


def test_shared_scenario_weights_with_unequal_group_sizes(monkeypatch):
    """Hand-calculated weighted wins check grouping and pairing, not sklearn's arithmetic."""
    class FixedDraws:
        def dirichlet(self, alpha, size):
            np.testing.assert_array_equal(alpha, np.ones(3))
            assert size == 2
            return np.array([[0.2, 0.3, 0.5], [0.5, 0.4, 0.1]])

    monkeypatch.setattr(np.random, "default_rng", lambda seed: FixedDraws())
    result = paired_gap_credibility(
        [0, 0, 1, 1], [0, 2, 1, 3], [0, 2, 3, 1], ["a", "a", "b", "c"], n_draws=2
    )
    # Base wins: (.5*w_b + w_c)/(w_b+w_c); augmentation exchanges b and c.
    margins = np.array([-0.134375, 0.28])
    assert result.baseline_auc == result.augmented_auc == 0.75
    assert result.posterior_probability == 0.5
    np.testing.assert_allclose(
        [result.credible_lo, result.credible_hi], np.quantile(margins, [0.025, 0.975])
    )


def test_vectorized_draws_match_sklearn_with_ties_and_unequal_groups():
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, 90)
    y[:2] = [0, 1]
    b, a = rng.integers(0, 6, 90).astype(float), rng.normal(size=90).round(1)
    groups = np.sort(rng.integers(0, 25, 90))
    unique, inverse = np.unique(groups, return_inverse=True)
    # 600 draws crosses the 512 batch boundary, so the expected weights are drawn in the same order.
    generator = np.random.default_rng(3)
    weights = np.vstack([generator.dirichlet(np.ones(len(unique)), size=n) for n in (512, 88)])
    base = np.array([roc_auc_score(y, b, sample_weight=w[inverse]) for w in weights])
    aug = np.array([roc_auc_score(y, a, sample_weight=w[inverse]) for w in weights])
    draws = aug - base - .05 * (1 - base)
    r = paired_gap_credibility(y, b, a, groups, n_draws=600, seed=3)
    assert r.posterior_probability == np.mean(draws >= 0)
    assert r.credible_lo == pytest.approx(np.quantile(draws, .025), abs=1e-12)
    assert r.credible_hi == pytest.approx(np.quantile(draws, .975), abs=1e-12)
    assert r.baseline_credible_lo == pytest.approx(np.quantile(base, .025), abs=1e-12)
    assert r.augmented_credible_hi == pytest.approx(np.quantile(aug, .975), abs=1e-12)
