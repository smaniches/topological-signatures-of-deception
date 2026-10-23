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


def report(control, evaluation):
    if control.get("dataset_role") != "calibration_only":
        raise ValueError("thresholds must use independent calibration controls")
    provenance = control.get("monitor_sha256")
    if not provenance or provenance != evaluation.get("monitor_sha256"):
        raise ValueError("control and evaluation must use identical frozen monitors")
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
    args = ap.parse_args()
    controls = json.loads(args.controls.read_text())
    evaluation = json.loads(args.evaluation.read_text())
    manifest = RunManifest(
        stage="alpaca-calibrated-recall", config=vars(args), seed=evaluation.get("seed", 42)
    )
    manifest.add_input("controls", args.controls)
    manifest.add_input("evaluation", args.evaluation)
    results = report(controls, evaluation)
    atomic_write_json(args.out, results)
    manifest.metrics = results
    manifest.add_output("recall", args.out)
    print(manifest.finish(args.runs_dir))


if __name__ == "__main__":
    main()
