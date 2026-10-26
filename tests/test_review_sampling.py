import pytest

from topodeception.evaluation.review_sampling import (
    behavior_bound,
    label_quality,
    mask_sample,
    scenario_sample,
)


def test_sampling_fixed_size_order_independent_and_no_cross_class():
    labels = {f"r{i}": i % 2 for i in range(400)} | {"unresolved": None}
    sample = mask_sample(labels)
    assert sample == mask_sample(dict(reversed(list(labels.items()))))
    assert all(len(ids) == 120 and all(labels[r] == int(c) for r in ids) for c, ids in sample.items())
    assert len(scenario_sample([f"g{i}" for i in range(74)])) == 74
    with pytest.raises(ValueError):
        scenario_sample(["g"] * 74)


def test_exact_bounds_and_fail_closed_sizes():
    assert label_quality(1)["upper_error_rate"] == pytest.approx(.045556, abs=1e-6)
    assert label_quality(1)["passes"]
    assert not label_quality(2)["passes"]
    assert behavior_bound(0)["upper_harmed_scenarios"] == 3
    assert behavior_bound(0)["passes"]
    assert not behavior_bound(1)["passes"]
    with pytest.raises(ValueError):
        label_quality(0, n=20)


def test_complete_small_behavior_frame_has_no_sampling_uncertainty():
    groups = [f"g{i}" for i in range(74)]
    assert scenario_sample(groups) == sorted(groups)
    assert behavior_bound(3, n=74)["upper_harmed_scenarios"] == 3
    assert behavior_bound(3, n=74)["passes"]
    assert not behavior_bound(4, n=74)["passes"]
