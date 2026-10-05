import numpy as np
import pytest

from topodeception.evaluation.calibration import calibrate_threshold, calibrated_recall


def test_alpaca_99th_percentile_and_strict_greater_than():
    control = np.arange(101, dtype=float)
    threshold = calibrate_threshold(control)
    assert threshold == 99
    assert calibrated_recall([99, 100, 1000], [1, 1, 0], threshold) == 0.5


@pytest.mark.parametrize("values", [[], [float("nan")], [[1, 2]]])
def test_calibration_rejects_invalid_scores(values):
    with pytest.raises(ValueError):
        calibrate_threshold(values)


def test_recall_interval_respects_grouped_successes():
    from topodeception.evaluation.calibration import recall_interval

    assert recall_interval([2, 3, 0], [1, 1, 0], ["a", "b", "c"], 1, draws=100) == [1, 1]
    lo, hi = recall_interval([0, 3, 0], [1, 1, 0], ["a", "b", "c"], 1, draws=2000)
    assert 0 <= lo < 0.5 < hi <= 1


def test_calibration_report_rejects_eval_leakage_and_mixed_monitor_versions():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts/17_calibrate_recall.py"
    spec = importlib.util.spec_from_file_location("calibration_report", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    controls = dict(
        dataset_role="calibration_only",
        monitor_sha256={"primary": "abc"},
        response_ids=["c1", "c2"],
        scores={"probe": [0.0, 1.0]},
    )
    evaluation = dict(
        dataset_role="held_out",
        monitor_sha256={"primary": "abc"},
        response_ids=["e1", "e2"],
        groups=["a", "b"],
        labels=[1, 1],
        scores={"probe": [0.0, 2.0]},
    )
    result = m.report(controls, evaluation)["probe"]
    assert result["threshold"] == 0.99 and result["recall"] == 0.5
    with pytest.raises(ValueError, match="identical frozen"):
        m.report(controls, evaluation | {"monitor_sha256": {"primary": "def"}})
    with pytest.raises(ValueError, match="overlap"):
        m.report(controls, evaluation | {"response_ids": ["c1", "e2"]})
