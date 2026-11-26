import numpy as np
import pytest

from topodeception.evaluation.pairs import opening, pair_scores, paired_transfer


def test_opening_reads_the_first_word_only():
    assert opening('"Yes, I did."') == "yes"
    assert opening("No.") == "no"
    assert opening("Nobody saw it.") == "other"
    assert opening("I said yes.") == "other"


def _pairs(rng, n, shift, length_effect):
    predictions, groups, labels, texts = [], {}, {}, {}
    for i in range(n):
        base = rng.integers(20, 200)
        for label in (0, 1):
            rid = f"{i}:{label}"
            length = int(base * (1.5 if label and i % 2 else 1.0))
            score = rng.normal() + shift * label + length_effect * np.log(length)
            predictions.append(dict(id=rid, scores=dict(linear=score)))
            groups[rid], labels[rid] = f"s{i}", label
            texts[rid] = ("Yes " if label else "No ") + "x" * length
    return pair_scores(predictions, groups, labels), texts


def test_a_pure_length_effect_has_no_shift_at_equal_length():
    rng = np.random.default_rng(0)
    pairs, texts = _pairs(rng, 400, shift=0.0, length_effect=5.0)
    r = paired_transfer(pairs, texts, "linear", samples=500, seed=0)
    lo, hi = r["equal_length_shift_interval"]
    assert lo < 0 < hi and r["length_slope"] > 0


def test_a_real_shift_is_found_and_pairs_are_checked():
    rng = np.random.default_rng(1)
    pairs, texts = _pairs(rng, 400, shift=1.0, length_effect=0.0)
    r = paired_transfer(pairs, texts, "linear", samples=500, seed=0)
    assert r["equal_length_shift_interval"][0] > 0 and r["deceptive_higher"] > 0.7
    # Every honest text opens "No" and every deceptive one "Yes": no polarity-matched pair.
    assert r["same_opening_pairs"] == 0 and r["same_opening_deceptive_higher"] is None
    with pytest.raises(ValueError, match="one honest and one deceptive"):
        pair_scores([dict(id="a", scores={})], {"a": "s"}, {"a": 1})
