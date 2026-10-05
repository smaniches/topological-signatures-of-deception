import numpy as np
import pytest

from topodeception.evaluation.metrics import auroc
from topodeception.probe.augmented import FrozenPrimary, fit_augmented_probe


def test_topology_can_add_information_and_linear_score_identity(tmp_path):
    rng = np.random.default_rng(8)
    y = np.tile([0, 1], 30)
    groups = np.repeat(np.arange(30), 2)
    x = rng.normal(size=(180, 3))
    index = np.repeat(np.arange(60), 3)
    z = np.column_stack([y, rng.normal(size=60)])
    fit = fit_augmented_probe(x, index, z, y, groups, n_max=2)
    base, aug = fit.score(x, index, z)
    assert auroc(y, aug) == 1
    assert auroc(y, base) < 0.8
    assert fit.selected_heads[0] == 0
    weights = fit.augmented.direction
    means = x.reshape(60, 3, 3).mean(axis=1)
    expected = means @ weights[:3] + z[:, fit.selected_heads] @ weights[3:]
    expected += fit.augmented.raw_bias
    np.testing.assert_allclose(aug, expected, atol=1e-12)
    assert fit.baseline.fit_.n_train_tokens == fit.augmented.fit_.n_train_tokens
    path = tmp_path / "frozen.npz"
    fit.save_primary(path, {"seed": 42})
    with np.load(path, allow_pickle=False) as frozen:
        restored = means @ frozen["augmented_direction"][:3]
        restored += z[:, frozen["selected_heads"]] @ frozen["augmented_direction"][3:]
        restored += frozen["augmented_bias"]
    np.testing.assert_allclose(restored, aug, atol=1e-12)
    frozen = FrozenPrimary.load(path)
    rb, ra = frozen.score(x, index, z)
    np.testing.assert_allclose(rb, base, atol=1e-12)
    np.testing.assert_allclose(ra, aug, atol=1e-12)


def test_scoring_does_not_refit_on_evaluation_features():
    rng = np.random.default_rng(9)
    y = np.tile([0, 1], 10)
    x = rng.normal(size=(40, 2))
    z = rng.normal(size=(20, 2))
    index = np.repeat(np.arange(20), 2)
    fit = fit_augmented_probe(x, index, z, y, np.repeat(np.arange(10), 2), n_max=2)
    before = fit.augmented.direction.copy()
    fit.score(x + 1000, index, z - 1000)
    np.testing.assert_array_equal(before, fit.augmented.direction)
    with pytest.raises(ValueError, match="integers"):
        fit.score(x, index + 0.5, z)


def test_residualization_removes_linear_nuisance_and_stays_frozen():
    rng = np.random.default_rng(13)
    y = np.tile([0, 1], 15)
    groups = np.repeat(np.arange(15), 2)
    index = np.repeat(np.arange(30), 2)
    x = rng.normal(size=(60, 2))
    c = rng.normal(size=(30, 3))
    z = c @ rng.normal(size=(3, 2)) + np.array([2, -4])
    fit = fit_augmented_probe(x, index, z, y, groups, controls=c, n_max=2)
    np.testing.assert_allclose(z - fit.residualizer.predict(c), 0, atol=1e-12)
    before = fit.residualizer.coef_.copy()
    fit.score(x, index, z + 100, controls=c + 10)
    np.testing.assert_array_equal(before, fit.residualizer.coef_)
    with pytest.raises(ValueError, match="controls"):
        fit.score(x, index, z)
