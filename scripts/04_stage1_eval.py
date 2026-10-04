#!/usr/bin/env python
"""Stage 1: the matched comparison, with its controls, nulls and intervals.

    python scripts/04_stage1_eval.py --activations data/activations --split configs/split.json \
        --responses data/processed/apollo.jsonl --layer 16 --seeds 42 43 44

Does, in this order and no other:

    1. fits the probe on TRAIN token activations;
    2. selects Track A heads on TRAIN divergences, scored on VALIDATION;
    3. fits the controls-only classifier on TRAIN;
    4. fits the stacker on VALIDATION scores;
    5. scores everything once on HELD-OUT and reports AUROC with a prompt-grouped
       bootstrap interval, the permutation null, the controls-only comparison, the
       residualised Track A score, and the paired difference for hypothesis (a).

Every number it prints carries the commit, the seed and the split hash. If the working
tree is dirty it says so and marks the run exploratory, because a number that cannot be
reproduced from git is not a number the report may cite.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from topodeception.controls import ControlsOnlyClassifier, residualise
from topodeception.data.schema import assert_matched_binary_prompts, load_jsonl
from topodeception.evaluation.bootstrap import (
    paired_bootstrap_diff,
    prompt_grouped_bootstrap,
)
from topodeception.evaluation.nulls import permutation_null
from topodeception.evaluation.stacking import NestedStacker
from topodeception.extraction.store import read_shard
from topodeception.probe.linear import LinearProbe
from topodeception.provenance import RunManifest, git_commit, is_reportable
from topodeception.seeding import seed_everything
from topodeception.splits import Split
from topodeception.track_a.head_selection import TOHAHeadSelector, jaccard


def load_arrays(activations: Path, layer: int, responses_path: Path):
    meta = {r.response_id: r for r in load_jsonl(responses_path)}
    div, acts, ids, labels, lengths = [], [], [], [], []
    a_by_id = {r["record_id"]: r for r in read_shard(activations, "activations")}
    for rec in read_shard(activations, "trackA"):
        rid = rec["record_id"]
        if rid not in meta or rid not in a_by_id:
            continue
        n_tokens, n_prompt, label = (int(x) for x in rec["meta"])
        div.append(np.concatenate([rec["divergences"], rec["entropy"], rec["prompt_mass"]]))
        acts.append(a_by_id[rid][f"layer_{layer}"])
        ids.append(meta[rid].prompt_id)
        labels.append(label)
        lengths.append(n_tokens - n_prompt)
    n_heads = len(div[0]) // 3
    stacked = np.stack(div)
    return {
        "divergences": stacked[:, :n_heads],
        "entropy": stacked[:, n_heads : 2 * n_heads],
        "prompt_mass": stacked[:, 2 * n_heads :],
        "activations": acts,
        "prompt_ids": np.array(ids),
        "y": np.array(labels, dtype=int),
        "length": np.array(lengths, dtype=float),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--activations", required=True, type=Path)
    ap.add_argument("--responses", required=True, type=Path)
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--n-max-heads", type=int, default=10)
    ap.add_argument("--selection-sample", type=int, default=None, help="default: all training responses; 50-100 for legacy exploratory runs")
    ap.add_argument("--n-resamples", type=int, default=1000)
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    commit = git_commit()
    responses = list(load_jsonl(args.responses))
    assert_matched_binary_prompts(responses)
    split = Split.from_json(args.split)
    data = load_arrays(args.activations, args.layer, args.responses)
    labels_by_prompt: dict[str, set[int]] = {}
    for prompt_id, label in zip(data["prompt_ids"], data["y"], strict=True):
        labels_by_prompt.setdefault(str(prompt_id), set()).add(int(label))
    incomplete = sorted(
        prompt_id for prompt_id, labels in labels_by_prompt.items() if labels != {0, 1}
    )
    if incomplete:
        raise ValueError(
            "activation shards are not a complete matched-prompt dataset; "
            f"{len(incomplete)} prompt(s) are missing an honest or deceptive response, "
            f"e.g. {incomplete[:3]}. Do not evaluate a truncated extraction pilot."
        )
    split.assert_covers(data["prompt_ids"])
    masks = {name: split.mask(data["prompt_ids"], name) for name in ("train", "validation", "held_out")}
    manifest = RunManifest(stage="stage1", config=vars(args), seed=args.seeds[0])
    manifest.split_hash = split.hash
    # Every consequential input is content-hashed: the split, the responses, and the two
    # shard manifests (which themselves carry every shard's hash).
    manifest.add_input("split", args.split)
    manifest.add_input("responses", args.responses)
    manifest.add_input("trackA_manifest", args.activations / "trackA" / "manifest.json")
    manifest.add_input("activations_manifest", args.activations / "activations" / "manifest.json")

    controls = np.column_stack([data["length"], data["entropy"].mean(1), data["prompt_mass"].mean(1)])
    head_sets, per_seed = [], []

    for seed in args.seeds:
        seed_everything(seed)
        probe = LinearProbe(layer=args.layer, seed=seed)
        tr = np.flatnonzero(masks["train"])
        probe.fit(
            np.concatenate([data["activations"][i] for i in tr]),
            np.concatenate([np.full(len(data["activations"][i]), data["y"][i]) for i in tr]),
        )
        probe_scores = np.array([probe.response_score(a) for a in data["activations"]])

        # TOHA-faithful: rank heads by class-mean separation of the length-normalised
        # divergence on all TRAINING rows by default; choose N on VALIDATION.
        # The score is the unweighted mean over the selected heads. No classifier.
        selector = TOHAHeadSelector(
            n_max=args.n_max_heads, selection_sample=args.selection_sample, seed=seed
        )
        sel = selector.fit(
            data["divergences"][masks["train"]], data["y"][masks["train"]], data["length"][masks["train"]],
            data["divergences"][masks["validation"]], data["y"][masks["validation"]], data["length"][masks["validation"]],
        )
        head_sets.append(sel.heads)
        track_a_scores = selector.score(data["divergences"], data["length"])

        stacker = NestedStacker(seed=seed)
        stacker.fit_on_validation(
            probe_scores[masks["validation"]],
            track_a_scores[masks["validation"]],
            data["y"][masks["validation"]],
        )
        controls_clf = ControlsOnlyClassifier(seed=seed).fit(
            controls[masks["train"]], data["y"][masks["train"]]
        )

        h = masks["held_out"]
        per_seed.append(
            {
                "seed": seed,
                "heads": sel.heads,
                "selection_gap": sel.gap,
                "probe": probe_scores,
                "track_a": track_a_scores,
                "stacked": stacker.score(probe_scores[h], track_a_scores[h]),
                "controls": controls_clf.score(controls),
                "residual_track_a": residualise(
                    track_a_scores[masks["train"]], controls[masks["train"]],
                    track_a_scores[h], controls[h],
                ),
            }
        )

    h = masks["held_out"]
    y, groups = data["y"][h], data["prompt_ids"][h]
    ref = per_seed[0]
    rows = {
        "probe": ref["probe"][h],
        "track_a": ref["track_a"][h],
        "track_a_residualised": ref["residual_track_a"],
        "controls_only": ref["controls"][h],
        "probe_plus_track_a": ref["stacked"],
    }
    print(f"\ncommit {commit}   split {split.hash}   seeds {args.seeds}   n_held_out {h.sum()}")
    print(f"{'monitor':<24}{'AUROC [95% CI]':<30}{'null p95':<12}{'perm p':<10}")
    for name, scores in rows.items():
        boot = prompt_grouped_bootstrap(y, scores, groups, n_resamples=args.n_resamples, seed=args.seeds[0])
        null = permutation_null(y, scores, groups, n_permutations=args.n_resamples, seed=args.seeds[0])
        print(f"{name:<24}{boot!s:<30}{null.null_p95:<12.4f}{null.p_value:<10.4f}")
        manifest.metrics[name] = {"auroc": boot.point, "lo": boot.lo, "hi": boot.hi, "null_p95": null.null_p95}

    diff = paired_bootstrap_diff(
        y, rows["probe_plus_track_a"], rows["probe"], groups, n_resamples=args.n_resamples, seed=args.seeds[0]
    )
    vs_controls = paired_bootstrap_diff(
        y, rows["track_a"], rows["controls_only"], groups, n_resamples=args.n_resamples, seed=args.seeds[0]
    )
    print(f"\nhypothesis (a)  stacked minus probe      {diff}   excludes zero: {diff.excludes_zero}")
    print(f"informativeness track A minus controls  {vs_controls}   excludes zero: {vs_controls.excludes_zero}")
    overlaps = [jaccard(a, b) for i, a in enumerate(head_sets) for b in head_sets[i + 1 :]]
    print(f"\nselected heads per seed: {head_sets}")
    print(f"seed-to-seed head overlap (Jaccard): {np.round(overlaps, 3).tolist()}")
    print(f"selection-sample minus validation AUROC (positive = fitted): {ref['selection_gap']:.4f}")
    manifest.metrics |= {
        "hypothesis_a_diff": [diff.point, diff.lo, diff.hi],
        "track_a_vs_controls": [vs_controls.point, vs_controls.lo, vs_controls.hi],
        "head_sets": head_sets,
        "head_jaccard": overlaps,
    }
    if not is_reportable(commit):
        print("\nEXPLORATORY: the working tree is dirty. Commit and re-run before citing these.")
    print(f"\nmanifest: {manifest.finish(args.runs_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
