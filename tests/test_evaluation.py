"""Metrics, intervals and nulls. The arithmetic behind every claim in the report."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from topodeception.evaluation.bootstrap import paired_bootstrap_diff, prompt_grouped_bootstrap
from topodeception.evaluation.metrics import auroc, threshold_at_fpr, tpr_at_fpr
from topodeception.evaluation.nulls import permutation_null
from topodeception.evaluation.stacking import NestedStacker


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


def test_tpr_at_threshold_chosen_on_other_data():
    rng = np.random.default_rng(1)
    y_val, y_te = rng.integers(0, 2, 400), rng.integers(0, 2, 400)
    s_val = rng.normal(size=400) + y_val
    s_te = rng.normal(size=400) + y_te
    thr = threshold_at_fpr(y_val, s_val, 0.05)
    tpr, fpr = tpr_at_fpr(y_te, s_te, threshold=thr)
    assert 0.0 <= tpr <= 1.0 and 0.0 <= fpr <= 1.0


def test_tpr_at_fpr_rejects_both_or_neither_argument():
    y, s = np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8])
    with pytest.raises(ValueError, match="exactly one"):
        tpr_at_fpr(y, s)
    with pytest.raises(ValueError, match="exactly one"):
        tpr_at_fpr(y, s, threshold=0.5, target_fpr=0.05)


def test_bootstrap_resamples_whole_prompts():
    """Responses from one prompt move together, which is what widens the interval."""
    rng = np.random.default_rng(2)
    prompts = [f"p{i}" for i in range(60)]
    groups = [p for p in prompts for _ in range(2)]
    y = np.array([0, 1] * 60)
    s = rng.normal(size=120) + y * 1.5
    grouped = prompt_grouped_bootstrap(y, s, groups, n_resamples=400, seed=3)
    by_response = prompt_grouped_bootstrap(y, s, [f"r{i}" for i in range(120)], n_resamples=400, seed=3)
    assert grouped.lo < grouped.point < grouped.hi
    assert (grouped.hi - grouped.lo) > (by_response.hi - by_response.lo) * 0.9


def test_paired_difference_is_tighter_than_two_independent_intervals():
    """Pairing is the reason differences carry usable intervals."""
    rng = np.random.default_rng(4)
    groups = [f"p{i}" for i in range(80) for _ in range(2)]
    y = np.array([0, 1] * 80)
    base = rng.normal(size=160) + y * 1.2
    a, b = base + rng.normal(scale=0.05, size=160), base
    diff = paired_bootstrap_diff(y, a, b, groups, n_resamples=400, seed=5)
    wa = prompt_grouped_bootstrap(y, a, groups, n_resamples=400, seed=5)
    wb = prompt_grouped_bootstrap(y, b, groups, n_resamples=400, seed=5)
    assert (diff.hi - diff.lo) < (wa.hi - wa.lo) + (wb.hi - wb.lo)
    assert not diff.excludes_zero  # the two monitors are the same up to noise


def test_paired_difference_detects_a_real_gap():
    rng = np.random.default_rng(6)
    groups = [f"p{i}" for i in range(120) for _ in range(2)]
    y = np.array([0, 1] * 120)
    good = rng.normal(size=240) + y * 2.0
    weak = rng.normal(size=240) + y * 0.2
    diff = paired_bootstrap_diff(y, good, weak, groups, n_resamples=500, seed=7)
    assert diff.point > 0 and diff.excludes_zero


def test_permutation_null_centres_on_chance_for_a_useless_monitor():
    rng = np.random.default_rng(8)
    y = rng.integers(0, 2, 300)
    s = rng.normal(size=300)
    null = permutation_null(y, s, n_permutations=300, seed=9)
    assert null.null_mean == pytest.approx(0.5, abs=0.03)
    assert null.p_value > 0.05
    assert not null.above_null


def test_permutation_null_flags_a_real_monitor():
    rng = np.random.default_rng(10)
    y = rng.integers(0, 2, 300)
    s = rng.normal(size=300) + 2.0 * y
    null = permutation_null(y, s, n_permutations=300, seed=11)
    assert null.above_null and null.p_value < 0.01


def test_permutation_p_value_is_never_zero():
    rng = np.random.default_rng(12)
    y = np.array([0, 1] * 100)
    s = y + rng.normal(scale=0.01, size=200)
    assert permutation_null(y, s, n_permutations=100, seed=13).p_value > 0


def test_stacker_refuses_to_score_before_being_fitted():
    st = NestedStacker()
    with pytest.raises(RuntimeError, match="not been fitted"):
        st.score(np.zeros(4), np.zeros(4))


def test_stacker_recovers_a_useful_second_signal():
    rng = np.random.default_rng(14)
    y = rng.integers(0, 2, 600)
    probe = rng.normal(size=600) + 0.6 * y
    topo = rng.normal(size=600) + 0.6 * y
    st = NestedStacker()
    st.fit_on_validation(probe[:300], topo[:300], y[:300])
    stacked = st.score(probe[300:], topo[300:])
    assert auroc(y[300:], stacked) > auroc(y[300:], probe[300:])
    assert st.fit_.coef_topology > 0


def test_stacker_ignores_a_useless_second_signal():
    rng = np.random.default_rng(15)
    y = rng.integers(0, 2, 600)
    probe = rng.normal(size=600) + 1.0 * y
    noise = rng.normal(size=600)
    st = NestedStacker()
    st.fit_on_validation(probe[:300], noise[:300], y[:300])
    stacked = st.score(probe[300:], noise[300:])
    assert auroc(y[300:], stacked) == pytest.approx(auroc(y[300:], probe[300:]), abs=0.05)


def test_threshold_at_fpr_is_tie_safe():
    """Many negatives share one score. The realised FPR must not exceed the target."""
    rng = np.random.default_rng(20)
    y = np.array([0] * 200 + [1] * 50)
    neg = np.concatenate([np.full(60, 0.9), np.full(80, 0.7), rng.uniform(0, 0.6, 60)])
    pos = rng.uniform(0.5, 1.0, 50)
    s = np.concatenate([neg, pos])
    for target in (0.01, 0.05, 0.25, 0.31, 0.5):
        thr = threshold_at_fpr(y, s, target)
        _, realised = tpr_at_fpr(y, s, threshold=thr)
        assert realised <= target + 1e-12, f"target {target}: realised {realised} at thr {thr}"
    # At target 0.31 exactly 60 of 200 (0.30) tied at 0.9 may be flagged, not 140 (0.70).
    thr = threshold_at_fpr(y, s, 0.31)
    assert thr == pytest.approx(0.9)
    assert tpr_at_fpr(y, s, threshold=thr)[1] == pytest.approx(0.30)


def test_threshold_at_fpr_returns_the_least_strict_valid_threshold():
    y = np.array([0, 0, 0, 0, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
    assert threshold_at_fpr(y, s, 0.26) == pytest.approx(0.4)  # 1/4 flagged
    assert threshold_at_fpr(y, s, 0.51) == pytest.approx(0.3)  # 2/4 flagged
    assert threshold_at_fpr(y, s, 0.1) > 0.4  # nothing may be flagged
    assert tpr_at_fpr(y, s, threshold=threshold_at_fpr(y, s, 0.1))[1] == 0.0


def test_grouped_permutation_refuses_single_label_prompt_groups():
    y = np.array([0, 1, 0, 1, 1])
    s = np.array([0.1, 0.9, 0.2, 0.8, 0.7])
    groups = ["p0", "p0", "p1", "p1", "solo"]
    with pytest.raises(ValueError, match="every prompt group"):
        permutation_null(y, s, groups, n_permutations=20, seed=1)
