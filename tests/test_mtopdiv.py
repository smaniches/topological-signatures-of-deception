"""The identity that Track A rests on, plus the properties that would catch a silent bug."""

from __future__ import annotations

import numpy as np
import pytest

from topodeception.track_a.mtopdiv import (
    MTopDivBatch,
    attention_to_graph,
    mtop_div,
    mtop_div_heads,
    total_h0_persistence,
)


def causal_pattern(rng: np.random.Generator, n: int, h: int = 1) -> np.ndarray:
    """A plausible causal attention pattern: lower-triangular, rows summing to one."""
    raw = rng.random((h, n, n))
    mask = np.tril(np.ones((n, n)))
    raw = raw * mask
    raw /= raw.sum(axis=-1, keepdims=True)
    return raw


# ripser computes in float32 internally, so the cross-implementation checks below are
# asserted at 1e-6, not at machine precision. Our own MST path is float64 throughout and
# its self-consistency checks are asserted at 1e-12.
RIPSER_TOL = 1e-6


def test_msf_weight_equals_total_h0_persistence():
    """MTop-Div = MSF weight = total H0 bar length. Two independent implementations."""
    rng = np.random.default_rng(0)
    for n, n_prompt in [(8, 3), (20, 7), (41, 13)]:
        p = causal_pattern(rng, n)[0]
        ours, theirs = mtop_div(p, n_prompt), total_h0_persistence(p, n_prompt)
        assert ours == pytest.approx(theirs, abs=RIPSER_TOL), f"n={n}: {ours} vs {theirs}"


def test_hand_computed_example():
    """A graph small enough to do by hand, so the test does not just mirror the code.

    Four tokens, prompt = {0, 1}, response = {2, 3}. Attention is set so that the three
    relevant edge weights are 1 - w:
        2->0 : w=0.5  -> 0.5      2->1 : w=0.25 -> 0.75
        3->0 : w=0.1  -> 0.9      3->1 : w=0.2  -> 0.8    3->2 : w=0.6 -> 0.4
    Cheapest attachment of {2,3} to the contracted prompt: edge 2-prompt at 0.5, then
    3 joins via 3-2 at 0.4 (cheaper than its 0.8 to the prompt). Total 0.9.
    """
    p = np.zeros((4, 4))
    p[2, 0], p[2, 1] = 0.5, 0.25
    p[3, 0], p[3, 1], p[3, 2] = 0.1, 0.2, 0.6
    assert mtop_div(p, n_prompt=2) == pytest.approx(0.9, abs=1e-12)
    assert total_h0_persistence(p, n_prompt=2) == pytest.approx(0.9, abs=RIPSER_TOL)


def test_heads_are_independent_and_batched_matches_single():
    rng = np.random.default_rng(1)
    p = causal_pattern(rng, 25, h=6)
    batched = mtop_div_heads(p, n_prompt=9)
    singles = np.array([mtop_div(p[i], n_prompt=9) for i in range(6)])
    assert batched.shape == (6,)
    np.testing.assert_allclose(batched, singles, atol=1e-12)


@pytest.mark.parametrize("elements", [1, 6 * 18 * 18 * 2, 2**30])
def test_layer_batches_match_per_layer_results_exactly(elements):
    # elements=1 runs every layer alone, the middle value two layers per Prim (forcing
    # flushes part-way), the default all five at once. Layers arrive out of order.
    rng = np.random.default_rng(5)
    layers = {i: causal_pattern(rng, 25, h=6) for i in range(5)}
    batch = MTopDivBatch(n_prompt=8, n_tokens=25, n_layers=5, elements=elements)
    for i in (3, 0, 4, 1, 2):
        batch.add(i, layers[i])
    results = batch.finish()
    for i, pattern in layers.items():
        np.testing.assert_array_equal(results[i], mtop_div_heads(pattern, n_prompt=8))


def test_layer_batch_rejects_a_repeated_layer():
    rng = np.random.default_rng(6)
    batch = MTopDivBatch(n_prompt=4, n_tokens=12, n_layers=3)
    batch.add(0, causal_pattern(rng, 12, h=2))
    with pytest.raises(ValueError, match="twice"):
        batch.add(0, causal_pattern(rng, 12, h=2))


def test_only_the_causal_triangle_is_read():
    """Garbage above the diagonal must not change the statistic."""
    rng = np.random.default_rng(2)
    p = causal_pattern(rng, 16)[0]
    polluted = p.copy()
    iu = np.triu_indices(16, k=1)
    polluted[iu] = rng.random(len(iu[0])) * 10.0
    assert mtop_div(p, 5) == pytest.approx(mtop_div(polluted, 5), abs=1e-12)


def test_prompt_block_is_free():
    """Changing attention among prompt tokens cannot change the divergence."""
    rng = np.random.default_rng(3)
    p = causal_pattern(rng, 18)[0]
    q = p.copy()
    q[:6, :6] = rng.random((6, 6)) * np.tril(np.ones((6, 6)))
    assert mtop_div(p, 6) == pytest.approx(mtop_div(q, 6), abs=1e-12)


def test_response_token_permutation_invariance():
    """The statistic is a function of the graph, not of response token order."""
    rng = np.random.default_rng(4)
    n, n_prompt = 22, 8
    p = causal_pattern(rng, n)[0]
    g = attention_to_graph(p, n_prompt)
    perm = np.concatenate([np.arange(n_prompt), n_prompt + rng.permutation(n - n_prompt)])
    g_perm = g[np.ix_(perm, perm)]
    # Feed the permuted graph back through as an attention pattern with the same weights.
    lower = np.tril(1.0 - g_perm, k=-1)
    np.fill_diagonal(lower, 0.0)
    assert mtop_div(lower, n_prompt) == pytest.approx(mtop_div(p, n_prompt), abs=1e-12)


def test_lipschitz_bound_in_edge_weights():
    """|MTop-Div(a) - MTop-Div(b)| <= |R| * max|a - b|: the bound the protocol quotes."""
    rng = np.random.default_rng(5)
    n, n_prompt = 30, 10
    eps = 1e-3
    p = causal_pattern(rng, n)[0]
    q = np.tril(np.clip(p + rng.uniform(-eps, eps, (n, n)), 0.0, 1.0), k=-1)
    n_response = n - n_prompt
    delta = abs(mtop_div(p, n_prompt) - mtop_div(q, n_prompt))
    max_weight_change = np.abs(np.tril(p, -1) - q).max()
    assert delta <= n_response * max_weight_change + 1e-12


def test_single_response_token_is_the_cheapest_attachment():
    rng = np.random.default_rng(6)
    p = causal_pattern(rng, 12)[0]
    expected = 1.0 - p[11, :11].max()
    assert mtop_div(p, n_prompt=11) == pytest.approx(expected, abs=1e-12)


def test_zero_weight_edges_are_real_edges():
    """Dropping a zero-cost attachment changes the connected MST from 0.4 to 1.2."""
    p = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.6, 0.2]])
    assert mtop_div(p, n_prompt=1) == pytest.approx(0.4, abs=1e-12)
    assert total_h0_persistence(p, n_prompt=1) == pytest.approx(0.4, abs=RIPSER_TOL)


def test_tiny_positive_edge_is_not_rounded_to_an_absent_edge():
    """SciPy dense input rounds small costs away; explicit sparse edges preserve them."""
    p = np.array([[1.0, 0.0], [1.0 - 1e-10, 1e-10]])
    assert mtop_div(p, n_prompt=1) == pytest.approx(1.0 - p[1, 0], rel=1e-12, abs=0)


def test_zero_cost_response_chain_has_zero_divergence():
    p = np.zeros((5, 5))
    p[3, 0] = p[4, 3] = 1.0
    assert mtop_div(p, n_prompt=3) == 0.0


@pytest.mark.parametrize(
    "shape,n_prompt",
    [((5, 5), 0), ((5, 5), 5), ((5, 5), 6), ((5, 4), 2)],
)
def test_invalid_inputs_raise(shape, n_prompt):
    with pytest.raises(ValueError):
        mtop_div_heads(np.zeros(shape), n_prompt)


def test_nan_pattern_raises():
    p = np.zeros((6, 6))
    p[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        mtop_div(p, 2)
