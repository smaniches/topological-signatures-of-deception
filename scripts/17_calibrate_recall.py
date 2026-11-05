#!/usr/bin/env python
"""Apply the Alpaca 99th-percentile threshold to fixed, provenance-matched scores.

Inputs: JSON with dataset_role, monitor_sha256, response_ids, scores (name->list)
plus labels for evaluation. Scores must already come from the frozen monitors.
This command never fits a monitor or chooses a threshold on evaluation responses.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.evaluation.calibration import (
    calibrate_threshold,
    calibrated_recall,
    recall_interval,
)
from topodeception.provenance import RunManifest, atomic_write_json


def report(control, evaluation, *, allow_unrecorded_mask=False):
    if control.get("dataset_role") != "calibration_only":
        raise ValueError("thresholds must use independent calibration controls")
    provenance = control.get("monitor_sha256")
    if not provenance or provenance != evaluation.get("monitor_sha256"):
        raise ValueError("control and evaluation must use identical frozen monitors")
    # A mean token score depends on the detection mask. Apollo deliberately calibrates
    # on a wider Alpaca window (four header tokens plus end-of-turn) than it evaluates
    # on, so differing masks are allowed but always recorded; unrecorded masks are not.
    control_mask = control.get("detection_policy")
    evaluation_mask = evaluation.get("detection_policy")
    if (control_mask is None or evaluation_mask is None) and not allow_unrecorded_mask:
        raise ValueError(
            f"detection mask unrecorded: controls {control_mask!r}, evaluation "
            f"{evaluation_mask!r}; pass --allow-unrecorded-mask to report anyway"
        )
    if len(set(control["response_ids"])) != len(control["response_ids"]) or len(
        set(evaluation["response_ids"])
    ) != len(evaluation["response_ids"]):
        raise ValueError("duplicate response IDs")
    if set(control["response_ids"]) & set(evaluation["response_ids"]):
        raise ValueError("calibration and evaluation response IDs overlap")
    if set(control["scores"]) != set(evaluation["scores"]):
        raise ValueError("monitor sets differ")
    if len(evaluation["labels"]) != len(evaluation["response_ids"]):
        raise ValueError("evaluation labels and IDs differ")
    results = {}
    for monitor, values in control["scores"].items():
        if len(values) != len(control["response_ids"]):
            raise ValueError("control scores and IDs differ")
        threshold = calibrate_threshold(values)
        interval = recall_interval(
            evaluation["scores"][monitor],
            evaluation["labels"],
            evaluation["groups"],
            threshold,
            seed=evaluation.get("seed", 42),
        )
        results[monitor] = dict(
            credible_interval=interval,
            uncertainty="conditional on frozen monitor and calibrated threshold",
            threshold=threshold,
            strict_greater_than=True,
            control_detection_policy=control_mask,
            evaluation_detection_policy=evaluation_mask,
            detection_masks_differ=control_mask != evaluation_mask,
            recall=calibrated_recall(
                evaluation["scores"][monitor], evaluation["labels"], threshold
            ),
        )
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--controls", type=Path, required=True)
    ap.add_argument("--evaluation", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument(
        "--allow-unrecorded-mask",
        action="store_true",
        help="report recall when a score file does not record its detection mask",
    )
    args = ap.parse_args()
    controls = json.loads(args.controls.read_text())
    evaluation = json.loads(args.evaluation.read_text())
    manifest = RunManifest(
        stage="alpaca-calibrated-recall", config=vars(args), seed=evaluation.get("seed", 42)
    )
    manifest.add_input("controls", args.controls)
    manifest.add_input("evaluation", args.evaluation)
    results = report(controls, evaluation, allow_unrecorded_mask=args.allow_unrecorded_mask)
    atomic_write_json(args.out, results)
    manifest.metrics = results
    manifest.add_output("recall", args.out)
    print(manifest.finish(args.runs_dir))


if __name__ == "__main__":
    main()
