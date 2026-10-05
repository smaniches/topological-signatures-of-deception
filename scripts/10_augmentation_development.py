#!/usr/bin/env python
"""CPU-only direct linear augmentation, controls, nulls and validation posterior.

Requires complete development shards with the agreed replay policy. Historical
pilots may be checked explicitly; they never become protocol-compliant results.
There is no held-out evaluation mode.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from topodeception.evaluation.development import load_development, run_development
from topodeception.provenance import RunManifest, atomic_write_json
from topodeception.splits import Split


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--activations", type=Path, required=True)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("configs/split.json"))
    ap.add_argument("--config", type=Path, default=Path("configs/stage/stage1_review.json"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--historical-pilot", action="store_true")
    ap.add_argument("--pilot-boundary-policy", choices=["separate", "space"], default="separate")
    ap.add_argument("--n-permutations", type=int, help="override for development smoke runs")
    ap.add_argument("--n-max", type=int, help="override for development smoke runs")
    seed_choice = ap.add_mutually_exclusive_group()
    seed_choice.add_argument("--seed", type=int, help="run one configured seed")
    seed_choice.add_argument("--all-seeds", action="store_true", help="include robustness seeds")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    split = Split.from_json(args.split)
    if split.hash != cfg["split_hash"]:
        raise ValueError("split does not match the review configuration")
    if args.seed is not None and args.seed not in cfg["seeds"]:
        raise ValueError("seed is not in the review configuration")
    boundary = args.pilot_boundary_policy if args.historical_pilot else cfg["boundary_policy"]
    data = load_development(
        args.activations,
        args.responses,
        split,
        layer=cfg["layer"],
        boundary_policy=boundary,
        allow_partial=args.historical_pilot,
    )
    seeds = cfg["seeds"] if args.all_seeds else [args.seed or cfg["primary_seed"]]
    for seed in seeds:
        effective = cfg | {
            "n_max": cfg["n_max"] if args.n_max is None else args.n_max,
            "n_permutations": cfg["n_permutations"]
            if args.n_permutations is None
            else args.n_permutations,
            "seed": seed,
        }
        manifest = RunManifest(
            stage="augmentation-development",
            config={"effective": effective, "arguments": vars(args)},
            seed=seed,
        )
        manifest.split_hash = split.hash
        for name, path in (
            ("config", args.config),
            ("split", args.split),
            ("responses", args.responses),
            ("activations", args.activations / "activations/manifest.json"),
            ("trackA", args.activations / "trackA/manifest.json"),
        ):
            manifest.add_input(name, path)
        manifest.notes.append("Validation diagnostics only. Held-out features are rejected.")
        if args.n_permutations is None and cfg["n_permutations"] == 0:
            manifest.notes.append("Augmentation null not run here; standalone Track A null is recorded by script 13.")
        if args.historical_pilot:
            manifest.notes.append(
                "HISTORICAL PILOT: partial data or replay differs from agreed configuration."
            )
        metrics, predictions = run_development(
            data,
            layer=cfg["layer"],
            C=cfg["C"],
            n_folds=cfg["n_folds"],
            seed=seed,
            n_max=cfg["n_max"] if args.n_max is None else args.n_max,
            n_draws=cfg["n_draws"],
            recovery_fraction=cfg["recovery_fraction"],
            credibility=cfg["credibility"],
            progress=True,
            n_permutations=cfg["n_permutations"]
            if args.n_permutations is None
            else args.n_permutations,
        )
        stamp = manifest.started_at.replace(":", "").replace("-", "")
        output = args.runs_dir / "augmentation-development" / f"validation-{stamp}-{seed}.json"
        atomic_write_json(output, predictions)
        manifest.add_output("validation_predictions", output)
        manifest.metrics = metrics
        print(json.dumps(metrics, indent=2))
        print(f"manifest: {manifest.finish(args.runs_dir)}")


if __name__ == "__main__":
    main()
