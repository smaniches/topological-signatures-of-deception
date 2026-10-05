#!/usr/bin/env python
"""Add paired scenario posterior intervals to already saved validation scores.

No fitting, selection, extraction or held-out reads. Original fit provenance is retained.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.evaluation.credibility import paired_gap_credibility
from topodeception.provenance import RunManifest, hash_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-manifest", type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()
    original = json.loads(args.fit_manifest.read_text())
    if original["stage"] != "augmentation-development":
        raise ValueError("only validation-development manifests are accepted")
    path, expected_hash = original["outputs"]["validation_predictions"].rsplit("@", 1)
    predictions = Path(path)
    if hash_file(predictions) != expected_hash:
        raise ValueError("prediction artifact differs from fit manifest")
    rows = json.loads(predictions.read_text())
    y = [r["label"] for r in rows]
    groups = [r["scenario_id"] for r in rows]
    seed = original["seed"]
    config = original["config"].get("effective", original["config"])
    manifest = RunManifest(
        stage="development-posterior",
        config={
            "fit_commit": original["commit"],
            "n_draws": config["n_draws"],
            "recovery_fraction": config["recovery_fraction"],
            "credibility": config["credibility"],
        },
        seed=seed,
    )
    manifest.split_hash = original["split_hash"]
    manifest.add_input("fit_manifest", args.fit_manifest)
    manifest.add_input("validation_predictions", predictions)
    kwargs = dict(
        n_draws=config["n_draws"],
        recovery_fraction=config["recovery_fraction"],
        credibility=config["credibility"],
        seed=seed,
    )
    baseline = [r["probe"] for r in rows]
    augmented = [r["probe_plus_topology"] for r in rows]
    result = paired_gap_credibility(y, baseline, augmented, groups, **kwargs)
    intervals = {}
    for name in (
        "probe",
        "probe_plus_topology",
        "probe_plus_controls",
        "controls_only",
        "probe_plus_residual_topology",
    ):
        scores = [r[name] for r in rows]
        interval = paired_gap_credibility(y, scores, scores, groups, **kwargs)
        intervals[name] = {
            "auc": interval.baseline_auc,
            "lo": interval.baseline_credible_lo,
            "hi": interval.baseline_credible_hi,
        }
    manifest.metrics = {"primary_comparison": asdict(result), "auc_intervals": intervals}
    print(json.dumps(manifest.metrics, indent=2))
    print(f"manifest: {manifest.finish(args.runs_dir)}")


if __name__ == "__main__":
    main()
