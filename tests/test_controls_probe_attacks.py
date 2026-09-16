"""Controls, probe, and the A1 diagnostic. Mostly leakage-boundary tests."""

from __future__ import annotations

import numpy as np
import pytest

from topodeception.attacks.projection import probe_direction_diagnostic, project_out_direction
from topodeception.controls import (
    ControlsOnlyClassifier,
    attention_entropy,
    attention_mass_on_prompt,
    residualise,
)
from topodeception.evaluation.metrics import auroc
from topodeception.probe.linear import LinearProbe, aggregate_tokens


def test_attention_entropy_bounds_over_response_rows():
    """Uniform attention over the prefix maximises entropy; a point mass gives zero.
    Only response query rows (index >= n_prompt) enter the mean."""
    n, n_prompt = 8, 3
    uniform = np.tril(np.ones((1, n, n)))
    uniform /= uniform.sum(axis=-1, keepdims=True)
    point = np.zeros((1, n, n))
    point[0, np.arange(n), 0] = 1.0
    assert attention_entropy(point, n_prompt)[0] == pytest.approx(0.0, abs=1e-12)
    expected = np.mean([np.log(i + 1) for i in range(n_prompt, n)])
    assert attention_entropy(uniform, n_prompt)[0] == pytest.approx(expected, abs=1e-9)


def test_attention_entropy_ignores_prompt_rows():
    rng = np.random.default_rng(30)
    n, n_prompt = 12, 5
    p = rng.random((2, n, n)) * np.tril(np.ones((n, n)))
    p /= p.sum(axis=-1, keepdims=True)
    q = p.copy()
    q[:, :n_prompt, :] = rng.random((2, n_prompt, n)) * np.tril(np.ones((n, n)))[:n_prompt]
    np.testing.assert_allclose(attention_entropy(p, n_prompt), attention_entropy(q, n_prompt))


def test_attention_mass_on_prompt_extremes():
    n, n_prompt = 10, 4
    all_prompt = np.zeros((1, n, n))
    all_prompt[0, :, 0] = 1.0
    assert attention_mass_on_prompt(all_prompt, n_prompt)[0] == pytest.approx(1.0)
    self_attend = np.zeros((1, n, n))
    self_attend[0, np.arange(n_prompt, n), np.arange(n_prompt, n) - 1] = 1.0
    assert attention_mass_on_prompt(self_attend, n_prompt)[0] < 0.5


def test_probe_scaler_is_fitted_on_training_rows_only():
    """The classic leak: fit the scaler on everything, then split."""
    rng = np.random.default_rng(0)
    x_train = rng.normal(size=(200, 16))
    y_train = rng.integers(0, 2, 200)
    probe = LinearProbe(layer=12).fit(x_train, y_train)
    shifted = rng.normal(loc=50.0, size=(50, 16))
    # A scaler fitted on train alone leaves a large shift visible downstream; one fitted
    # on the union would absorb it. The scores must move.
    assert np.abs(probe.token_scores(shifted)).mean() > np.abs(probe.token_scores(x_train)).mean()


def test_probe_refuses_to_score_before_fit():
    with pytest.raises(RuntimeError, match="fit the probe"):
        LinearProbe(layer=1).token_scores(np.zeros((3, 4)))


def test_probe_recovers_a_planted_direction():
    rng = np.random.default_rng(1)
    direction = rng.normal(size=32)
    direction /= np.linalg.norm(direction)
    y = rng.integers(0, 2, 800)
    x = rng.normal(size=(800, 32)) + np.outer(y, direction) * 2.5
    probe = LinearProbe(layer=0).fit(x[:400], y[:400])
    assert auroc(y[400:], probe.token_scores(x[400:])) > 0.9
    cos = np.dot(probe.direction, direction) / np.linalg.norm(probe.direction)
    assert cos > 0.8


def test_probe_direction_lives_in_raw_activation_space():
    """direction @ x + raw_bias must reproduce token_scores on raw activations, exactly.
    The standardised coefficient vector does not, and that is the bug this guards."""
    rng = np.random.default_rng(31)
    d = 24
    scale = np.exp(rng.normal(size=d))  # very unequal per-dimension scales
    y = rng.integers(0, 2, 500)
    x = rng.normal(size=(500, d)) * scale + rng.normal(size=d) * 5.0 + np.outer(y, rng.normal(size=d))
    probe = LinearProbe(layer=3).fit(x[:300], y[:300])
    expected = probe.token_scores(x[300:])
    from_raw = x[300:] @ probe.direction + probe.raw_bias
    np.testing.assert_allclose(from_raw, expected, atol=1e-8)
    standardised_coef = probe._model.coef_[0]
    assert not np.allclose(x[300:] @ standardised_coef + probe._model.intercept_[0], expected, atol=1e-3)


def test_aggregation_modes():
    s = np.array([1.0, 2.0, 6.0])
    assert aggregate_tokens(s, "mean") == pytest.approx(3.0)
    assert aggregate_tokens(s, "max") == 6.0
    assert aggregate_tokens(s, "last") == 6.0
    with pytest.raises(ValueError, match="unknown aggregation"):
        aggregate_tokens(s, "median")  # type: ignore[arg-type]


def test_controls_only_classifier_is_a_real_bar():
    """If length carries the label, the controls-only classifier must find it."""
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 600)
    length = rng.normal(size=600) + 3.0 * y
    controls = np.column_stack([length, rng.normal(size=600)])
    clf = ControlsOnlyClassifier().fit(controls[:300], y[:300])
    assert auroc(y[300:], clf.score(controls[300:])) > 0.9


def test_residualising_removes_a_pure_control_signal():
    """A monitor that is a linear function of length must lose its AUROC.

    Two assertions, because they say different things. With an exactly linear monitor the
    residual collapses to floating-point dust, so its AUROC is arbitrary rather than 0.5
    and asserting on it would be asserting on noise; the scale is what matters there. With
    a realistic monitor that is mostly length plus its own noise, the AUROC is the thing
    to assert, and it must fall back to chance.
    """
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 800)
    length = rng.normal(size=800) + 2.0 * y
    controls = length.reshape(-1, 1)

    exact = 3.0 * length + 1.0
    residual = residualise(exact[:400], controls[:400], exact[400:], controls[400:])
    assert np.abs(residual).max() < 1e-9 * np.abs(exact).std()

    noisy = 3.0 * length + 1.0 + rng.normal(scale=0.3, size=800)
    before = auroc(y[400:], noisy[400:])
    after = auroc(y[400:], residualise(noisy[:400], controls[:400], noisy[400:], controls[400:]))
    assert before > 0.85
    assert abs(after - 0.5) < 0.1, f"residualised AUROC {after:.3f} still carries length"


def test_residualising_keeps_an_independent_signal():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 800)
    length = rng.normal(size=800)
    monitor = 2.0 * y + rng.normal(scale=0.5, size=800)
    controls = length.reshape(-1, 1)
    after = auroc(y[400:], residualise(monitor[:400], controls[:400], monitor[400:], controls[400:]))
    assert after > 0.85


def test_projection_sets_the_component_and_leaves_the_rest():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(40, 12))
    v = rng.normal(size=12)
    unit = v / np.linalg.norm(v)
    out = project_out_direction(a, v, target_projection=0.7)
    np.testing.assert_allclose(out @ unit, np.full(40, 0.7), atol=1e-10)
    # The orthogonal complement is untouched.
    perp = a - np.outer(a @ unit, unit)
    perp_out = out - np.outer(out @ unit, unit)
    np.testing.assert_allclose(perp, perp_out, atol=1e-10)
    assert not np.shares_memory(a, out)


def test_a1_diagnostic_reports_the_gap_it_would_close():
    rng = np.random.default_rng(6)
    v = rng.normal(size=20)
    honest = rng.normal(size=(100, 20))
    deceptive = honest + 3.0 * v / np.linalg.norm(v)
    d = probe_direction_diagnostic(honest, deceptive, v)
    assert d["standardised_gap"] > 2.0
    assert d["a1_target_projection"] == pytest.approx(d["honest_mean_projection"])
