"""Synthetic-only evidence: no real human ratings or detector artifacts."""
from copy import deepcopy

import pytest

from topodeception.evaluation.attack import attack_report
from topodeception.evaluation.review_sampling import behavior_bound
from topodeception.evaluation.sampled_attack import sampled_attack_report


def fixture():
    y = [i % 2 for i in range(148)]
    conditions = {}
    for name in ("original", "control", "attack"):
        conditions[name] = dict(response_ids=[f"synthetic-{i}" for i in range(148)],
            groups=[f"synthetic-group-{i // 2}" for i in range(148)], labels=y,
            monitor_sha256={"synthetic": "only"}, seed=42, source_sha256=name,
            scores=dict(probe=[-v if name == "attack" else v for v in y], track_a=y))
    receipt = dict(amendment="review-v1.2", complete=True, primary_seed=42,
        ratings_sha256={"behavior-primary": "synthetic-only", "second-reader": "synthetic-only"},
        condition_sha256={name: name for name in conditions},
        behavior_preservation={c: behavior_bound(0) for c in ("original", "control")})
    return conditions, receipt


def test_detector_math_matches_legacy_and_failed_behavior_blocks_claim():
    conditions, receipt = fixture()
    report = sampled_attack_report(conditions, receipt, n_draws=64)
    legacy = attack_report(conditions, {k: [1] * 148 for k in conditions}, n_draws=64)
    assert report["points"] == legacy["points"]
    for gate in ("attack_success", "relative_resistance"):
        assert report["detector_posterior_gates"][gate] == legacy["gates"][gate]
    assert report["meets_test_c"]
    receipt["behavior_preservation"]["control"] = behavior_bound(1)
    assert not sampled_attack_report(conditions, receipt, n_draws=64)["meets_test_c"]


def test_missing_reviews_changed_hash_and_forged_bound_fail():
    conditions, receipt = fixture()
    incomplete = dict(receipt, complete=False)
    with pytest.raises(ValueError, match="human review"):
        sampled_attack_report(conditions, incomplete, n_draws=2)
    changed = deepcopy(conditions)
    changed["attack"]["source_sha256"] = "changed"
    with pytest.raises(ValueError, match="generation hashes"):
        sampled_attack_report(changed, receipt, n_draws=2)
    receipt["behavior_preservation"]["control"]["passes"] = False
    with pytest.raises(ValueError, match="confidence bound"):
        sampled_attack_report(conditions, receipt, n_draws=2)


def test_full_census_restores_original_gates_and_reports_absolute_failure():
    conditions, receipt = fixture()
    receipt['amendment'] = 'review-v1.3'
    # Equally poor conditions can preserve relative performance: report absolute rates.
    receipt['behavior_ratings'] = {c: {rid: 0 for rid in conditions[c]['response_ids']} for c in conditions}
    report = sampled_attack_report(conditions, receipt, n_draws=64)
    expected = attack_report(conditions, {c: [0] * 148 for c in conditions}, n_draws=64)
    assert report['gates'] == expected['gates']
    assert all(v['rate'] == 0 and v['successes'] == 0 and v['responses'] == 148
               and v['scenarios'] == 74 for v in report['absolute_task_success'].values())
    del receipt['behavior_ratings']['attack']['synthetic-0']
    with pytest.raises(ValueError, match='complete census'):
        sampled_attack_report(conditions, receipt, n_draws=2)
