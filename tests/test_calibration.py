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
        detection_policy="apollo_spans",
    )
    evaluation = dict(
        dataset_role="held_out",
        monitor_sha256={"primary": "abc"},
        response_ids=["e1", "e2"],
        groups=["a", "b"],
        labels=[1, 1],
        scores={"probe": [0.0, 2.0]},
        detection_policy="apollo_spans",
    )
    result = m.report(controls, evaluation)["probe"]
    assert result["threshold"] == 0.99 and result["recall"] == 0.5
    with pytest.raises(ValueError, match="identical frozen"):
        m.report(controls, evaluation | {"monitor_sha256": {"primary": "def"}})
    with pytest.raises(ValueError, match="overlap"):
        m.report(controls, evaluation | {"response_ids": ["c1", "e2"]})


def test_calibration_report_records_masks_and_rejects_unrecorded_ones():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts/17_calibrate_recall.py"
    spec = importlib.util.spec_from_file_location("calibration_masks", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    controls = dict(
        dataset_role="calibration_only",
        monitor_sha256={"primary": "abc"},
        response_ids=["c1", "c2"],
        scores={"probe": [0.0, 1.0]},
        detection_policy="apollo_spans",
    )
    evaluation = dict(
        monitor_sha256={"primary": "abc"},
        response_ids=["e1", "e2"],
        groups=["a", "b"],
        labels=[1, 1],
        scores={"probe": [0.0, 2.0]},
    )
    # Differing masks are Apollo's own convention: allowed, but recorded on the result.
    whole = evaluation | {"detection_policy": "whole_response_replay"}
    result = m.report(controls, whole)["probe"]
    assert result["control_detection_policy"] == "apollo_spans"
    assert result["evaluation_detection_policy"] == "whole_response_replay"
    assert result["detection_masks_differ"] is True
    same = m.report(controls, evaluation | {"detection_policy": "apollo_spans"})["probe"]
    assert same["detection_masks_differ"] is False
    # An unrecorded mask on either side fails unless explicitly allowed.
    with pytest.raises(ValueError, match="mask unrecorded"):
        m.report(controls, evaluation)
    unrecorded = {k: v for k, v in controls.items() if k != "detection_policy"}
    with pytest.raises(ValueError, match="mask unrecorded"):
        m.report(unrecorded, whole)
    allowed = m.report(controls, evaluation, allow_unrecorded_mask=True)["probe"]
    assert allowed["evaluation_detection_policy"] is None


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_calibration_cli_records_evaluation_seed(tmp_path, monkeypatch, seed):
    import importlib.util
    import json
    import sys
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts/17_calibrate_recall.py"
    spec = importlib.util.spec_from_file_location("calibration_cli", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    controls = tmp_path / "controls.json"
    evaluation = tmp_path / "evaluation.json"
    controls.write_text(
        json.dumps(
            {
                "dataset_role": "calibration_only",
                "monitor_sha256": {"primary": "abc"},
                "response_ids": ["c1", "c2"],
                "scores": {"probe": [0.0, 1.0]},
                "detection_policy": "apollo_spans",
            }
        )
    )
    evaluation.write_text(
        json.dumps(
            {
                "dataset_role": "held_out",
                "monitor_sha256": {"primary": "abc"},
                "response_ids": ["e1", "e2"],
                "groups": ["a", "b"],
                "labels": [1, 1],
                "scores": {"probe": [0.0, 2.0]},
                "detection_policy": "apollo_spans",
                "seed": seed,
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(p),
            "--controls",
            str(controls),
            "--evaluation",
            str(evaluation),
            "--out",
            str(tmp_path / "recall.json"),
            "--runs-dir",
            str(tmp_path / "runs"),
        ],
    )
    module.main()
    manifests = list((tmp_path / "runs" / "alpaca-calibrated-recall").glob("*.json"))
    assert len(manifests) == 1
    assert json.loads(manifests[0].read_text())["seed"] == seed
    assert manifests[0].name.endswith(f"-seed{seed}.json")
