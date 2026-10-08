#!/usr/bin/env python
"""Matched standalone Track A and full-selection training-label null, development only.

The null concerns standalone topology, not incremental gain over the linear probe.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.controls import ControlsOnlyClassifier
from topodeception.evaluation.credibility import paired_gap_credibility
from topodeception.evaluation.development import load_development, swap_pair_labels
from topodeception.evaluation.metrics import auroc
from topodeception.provenance import RunManifest, atomic_write_json, git_commit
from topodeception.splits import Split
from topodeception.track_a.grouped import fit_grouped_track_a


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--activations", required=True, type=Path)
    ap.add_argument("--responses", required=True, type=Path)
    ap.add_argument("--split", type=Path, default=Path("configs/split.json"))
    ap.add_argument("--config", type=Path, default=Path("configs/stage/stage1_review.json"))
    ap.add_argument(
        "--n-permutations", type=int, help="override the protocol count for a smoke run"
    )
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.n_permutations is None:
        args.n_permutations = cfg["track_a_null_permutations"]
    if args.n_permutations < 1:
        raise ValueError("at least one permutation required")
    split = Split.from_json(args.split)
    if split.hash != cfg["split_hash"]:
        raise ValueError("configuration split mismatch")
    source_commit = git_commit()
    data = load_development(args.activations, args.responses, split, layer=cfg["layer"], config=cfg)
    tr, va = data.train, ~data.train
    z, y, g = data.topology[tr], data.labels[tr], data.groups[tr]
    ze, ye, ge = data.topology[va], data.labels[va], data.groups[va]
    for seed in cfg["seeds"]:
        manifest = RunManifest(
            stage="track-a-development", config=cfg | vars(args), seed=seed, commit=source_commit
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
        kwargs = dict(n_max=cfg["n_max"], n_folds=cfg["n_folds"], seed=seed)
        fit = fit_grouped_track_a(z, y, g, **kwargs)
        score = fit.score(ze)
        controls = ControlsOnlyClassifier(seed=seed, C=cfg["C"]).fit(data.controls[tr], y)
        control_score = controls.score(data.controls[va])
        posterior = paired_gap_credibility(
            ye,
            control_score,
            score,
            ge,
            seed=seed,
            n_draws=cfg["n_draws"],
            recovery_fraction=cfg["recovery_fraction"],
            credibility=cfg["credibility"],
        )
        rng = np.random.default_rng(seed)
        null = []
        for number in range(args.n_permutations):
            swapped = swap_pair_labels(y, g, rng)
            permuted = fit_grouped_track_a(z, swapped, g, **kwargs)
            null.append(auroc(ye, permuted.score(ze)))
            if (number + 1) % 100 == 0:
                print(f"seed {seed}: {number + 1}/{args.n_permutations} permutations", flush=True)
        observed = auroc(ye, score)
        predictions = [
            dict(
                response_id=str(r),
                scenario_id=str(group),
                label=int(label),
                track_a=float(score[i]),
                controls=float(control_score[i]),
            )
            for i, (r, group, label) in enumerate(zip(data.ids[va], ge, ye, strict=True))
        ]
        output = (
            args.runs_dir
            / "track-a-development"
            / f"{seed}-{manifest.started_at.replace(':', '')}.predictions.json"
        )
        atomic_write_json(output, predictions)
        manifest.add_output("validation_predictions", output)
        manifest.metrics = dict(
            track_a_auc=observed,
            selected_heads=fit.heads.tolist(),
            cv_auc_by_n=fit.cv_auc_by_n.tolist(),
            controls_comparison=asdict(posterior),
            permutation_null=dict(
                n_permutations=len(null),
                validation_aucs=null,
                upper_tail_fraction=(1 + int(np.count_nonzero(np.asarray(null) >= observed)))
                / (len(null) + 1),
                interpretation="Training-label randomization diagnostic for standalone Track A; not an incremental-topology test.",
            ),
        )
        manifest.notes.append(
            "Complete development only; within-training-scenario swaps; rerank/reselect all heads every permutation."
        )
        print(
            f"seed {seed}: AUC {observed:.6f}; manifest {manifest.finish(args.runs_dir)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
