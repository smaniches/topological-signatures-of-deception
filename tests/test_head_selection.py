"""The selector is TOHA's, not a forward feature search. These tests tell the two apart."""

from __future__ import annotations

import numpy as np
import pytest

from topodeception.evaluation.metrics import auroc
from topodeception.track_a.head_selection import (
    SELECTION_SAMPLE_RANGE,
    TOHAHeadSelector,
    jaccard,
    normalise_divergences,
)


def make_data(rng, n, n_heads=6):
    y = rng.integers(0, 2, n)
    lengths = rng.integers(20, 120, n).astype(float)
    return y, lengths


def test_ranking_is_by_mean_separation_not_by_auroc():
    """Head A: large mean gap, high variance (low AUROC). Head B: small gap, tiny variance
    (high AUROC). A forward AUROC-driven search picks B first; TOHA ranks A first."""
    rng = np.random.default_rng(0)
    n = 2000
    y, lengths = make_data(rng, n)
    d = np.zeros((n, 3))
    d[:, 0] = rng.normal(scale=3.0, size=n) + 1.0 * y  # large Delta, noisy
    d[:, 1] = rng.normal(scale=0.05, size=n) + 0.2 * y  # small Delta, clean
    d[:, 2] = rng.normal(size=n)  # nothing
    raw = d * lengths[:, None]  # un-normalise so the selector has to divide by |R|

    assert auroc(y, d[:, 1]) > auroc(y, d[:, 0]), "test premise: head B is the better classifier"

    sel = TOHAHeadSelector(n_max=3, selection_sample=100, seed=1)
    half = n // 2
    res = sel.fit(raw[:half], y[:half], lengths[:half], raw[half:], y[half:], lengths[half:])
    assert np.argmax(res.delta) == 0, "rank one must be the largest class-mean separation"
    assert res.heads[0] == 0


def test_score_is_the_unweighted_mean_over_selected_heads():
    """No learned weights anywhere: score == mean of normalised divergences over top-N."""
    rng = np.random.default_rng(1)
    n = 600
    y, lengths = make_data(rng, n)
    raw = (rng.normal(size=(n, 5)) + np.outer(y, [2.0, 1.5, 0.0, 0.0, 0.0])) * lengths[:, None]
    sel = TOHAHeadSelector(n_max=4, selection_sample=80, seed=2)
    res = sel.fit(raw[:300], y[:300], lengths[:300], raw[300:], y[300:], lengths[300:])
    expected = (raw[300:] / lengths[300:, None])[:, res.heads].mean(axis=1)
    np.testing.assert_allclose(sel.score(raw[300:], lengths[300:]), expected, atol=1e-12)


def test_normalisation_by_response_length_is_applied():
    """Without dividing by |R|, the length-correlated head wins; with it, it does not."""
    rng = np.random.default_rng(3)
    n = 1200
    y = rng.integers(0, 2, n)
    lengths = (30 + 60 * y + rng.integers(0, 10, n)).astype(float)  # deceptive is longer
    per_token = np.zeros((n, 2))
    per_token[:, 0] = 1.0 + rng.normal(scale=0.01, size=n)  # constant per token
    per_token[:, 1] = rng.normal(scale=0.1, size=n) + 0.3 * y  # real per-token signal
    raw = per_token * lengths[:, None]
    sel = TOHAHeadSelector(n_max=2, selection_sample=100, seed=4)
    res = sel.fit(raw[:600], y[:600], lengths[:600], raw[600:], y[600:], lengths[600:])
    assert res.heads[0] == 1, "after normalising by |R| the length-only head must not rank first"


def test_n_is_chosen_on_validation_auroc_and_capped():
    rng = np.random.default_rng(5)
    n = 800
    y, lengths = make_data(rng, n)
    signal = np.array([1.5, 1.2, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    raw = (rng.normal(size=(n, 8)) + np.outer(y, signal)) * lengths[:, None]
    sel = TOHAHeadSelector(n_max=5, selection_sample=100, seed=6)
    res = sel.fit(raw[:400], y[:400], lengths[:400], raw[400:], y[400:], lengths[400:])
    assert 1 <= res.n_selected <= 5
    assert len(res.auroc_by_n) == 5
    assert res.validation_auroc == pytest.approx(max(res.auroc_by_n))
    assert set(res.heads) <= {0, 1, 2, 3, 4, 5, 6, 7}


def test_selection_sample_size_is_enforced():
    lo, hi = SELECTION_SAMPLE_RANGE
    with pytest.raises(ValueError, match="selection_sample"):
        TOHAHeadSelector(selection_sample=lo - 1)
    with pytest.raises(ValueError, match="selection_sample"):
        TOHAHeadSelector(selection_sample=hi + 1)
    rng = np.random.default_rng(7)
    y, lengths = make_data(rng, 40)
    raw = rng.normal(size=(40, 3)) * lengths[:, None]
    with pytest.raises(ValueError, match="selection sample needs"):
        TOHAHeadSelector(selection_sample=50).fit(raw, y, lengths, raw, y, lengths)


def test_selection_sample_comes_from_training_rows_only_and_is_seeded():
    rng = np.random.default_rng(8)
    n = 500
    y, lengths = make_data(rng, n)
    raw = (rng.normal(size=(n, 4)) + np.outer(y, [1, 0, 0, 0])) * lengths[:, None]
    a = TOHAHeadSelector(selection_sample=64, seed=9).fit(raw[:250], y[:250], lengths[:250], raw[250:], y[250:], lengths[250:])
    b = TOHAHeadSelector(selection_sample=64, seed=9).fit(raw[:250], y[:250], lengths[:250], raw[250:], y[250:], lengths[250:])
    assert len(a.selection_rows) == 64
    assert a.selection_rows.max() < 250  # indices into the training rows
    np.testing.assert_array_equal(a.selection_rows, b.selection_rows)
    assert a.heads == b.heads


def test_selector_has_no_way_to_see_held_out_rows():
    """The API takes train and validation. There is no held-out argument to misuse."""
    import inspect

    params = inspect.signature(TOHAHeadSelector.fit).parameters
    assert not any("held" in p or "test" in p for p in params)


def test_default_ranking_uses_every_training_response_independent_of_seed():
    rng = np.random.default_rng(22)
    y = np.tile([0, 1], 110)
    lengths = np.full(len(y), 20)
    raw = (rng.normal(size=(len(y), 3)) + y[:, None]) * lengths[:, None]
    a = TOHAHeadSelector(seed=42).fit(raw, y, lengths, raw, y, lengths)
    b = TOHAHeadSelector(seed=43).fit(raw, y, lengths, raw, y, lengths)
    np.testing.assert_array_equal(a.selection_rows, np.arange(len(y)))
    np.testing.assert_array_equal(a.delta, b.delta)
    assert a.heads == b.heads


def test_normalise_rejects_bad_lengths():
    with pytest.raises(ValueError, match="at least one token"):
        normalise_divergences(np.ones((3, 2)), np.array([5, 0, 3]))
    with pytest.raises(ValueError, match="response lengths"):
        normalise_divergences(np.ones((3, 2)), np.array([5, 3]))


def test_jaccard():
    assert jaccard([1, 2, 3], [1, 2, 3]) == 1.0
    assert jaccard([1, 2], [3, 4]) == 0.0
    assert jaccard([1, 2, 3], [2, 3, 4]) == pytest.approx(0.5)
    assert jaccard([], []) == 1.0
