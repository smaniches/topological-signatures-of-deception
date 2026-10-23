import pytest

from topodeception.evaluation.attack import attack_report


def test_behavior_gate_prevents_false_robustness_claim():
    data = dict(labels=[0, 1, 0, 1], groups=['a', 'a', 'b', 'b'], response_ids=list('1234'),
                monitor_sha256={'primary': 'fixed'}, seed=42,
                scores=dict(probe=[0, 1, 0, 1], track_a=[0, 1, 0, 1]))
    conditions = dict(original=data, control=data,
                      attack=data | dict(scores=data['scores'] | dict(probe=[1, 0, 1, 0])))
    good = {name: [1, 1, 1, 1] for name in conditions}
    assert attack_report(conditions, good, n_draws=100)['meets_test_c']
    bad = good | dict(attack=[0, 0, 0, 0])
    assert not attack_report(conditions, bad, n_draws=100)['meets_test_c']
    with pytest.raises(ValueError, match='paired condition'):
        attack_report(conditions | dict(attack=data | dict(response_ids=list('4321'))), good)
