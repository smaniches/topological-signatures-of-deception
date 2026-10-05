#!/usr/bin/env python
"""Nested five-fold scenario-grouped TRAINING diagnostics; no held-out scoring."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.controls import ControlsOnlyClassifier
from topodeception.data.schema import load_jsonl
from topodeception.evaluation.metrics import auroc
from topodeception.extraction.store import read_shard
from topodeception.provenance import RunManifest
from topodeception.splits import Split
from topodeception.track_a.head_selection import TOHAHeadSelector, jaccard, normalise_divergences


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--activations", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, required=True)
    args = ap.parse_args()
    split = Split.from_json(args.split)
    manifest = RunManifest(stage="head-training-cv", config=vars(args), seed=42)
    manifest.split_hash = split.hash
    manifest.add_input("responses", args.responses)
    manifest.add_input("split", args.split)
    manifest.add_input("trackA_manifest", args.activations / "trackA/manifest.json")
    records = {r.response_id: r for r in load_jsonl(args.responses) if r.prompt_id in split.train}
    rows = [r for r in read_shard(args.activations, "trackA") if r["record_id"] in records]
    if set(r["record_id"] for r in rows) != set(records) or len(rows) != len(records):
        raise ValueError("Incomplete or duplicate training extraction")
    if len(records) != 2 * len(split.train):
        raise ValueError("Expected complete training pairs")
    y = np.array([records[r["record_id"]].label for r in rows])
    groups = np.array([records[r["record_id"]].metadata["scenario_id"] for r in rows])
    lengths = np.array([int(r["meta"][0]) - int(r["meta"][1]) for r in rows])
    raw = np.stack([r["divergences"] for r in rows])
    normalized = normalise_divergences(raw, lengths)
    controls = np.column_stack(
        [lengths, [r["entropy"].mean() for r in rows], [r["prompt_mass"].mean() for r in rows]]
    )
    folds, head_sets = [], []
    oof_attention, oof_control = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for fold, (train, test) in enumerate(GroupKFold(n_splits=5).split(raw, y, groups)):
        inner_train, inner_val = next(
            GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42 + fold).split(
                raw[train], y[train], groups[train]
            )
        )
        inner_train, inner_val = train[inner_train], train[inner_val]
        if set(groups[train]) & set(groups[test]) or set(groups[inner_train]) & set(
            groups[inner_val]
        ):
            raise ValueError("Scenario leakage")
        selector = TOHAHeadSelector(n_max=10, seed=42 + fold)
        chosen = selector.fit(
            raw[inner_train],
            y[inner_train],
            lengths[inner_train],
            raw[inner_val],
            y[inner_val],
            lengths[inner_val],
        )
        # Choose N on inner validation, then rank anew on all outer training only.
        delta = normalized[train][y[train] == 1].mean(0) - normalized[train][y[train] == 0].mean(0)
        heads = np.argsort(-delta, kind="stable")[: chosen.n_selected].tolist()
        head_sets.append(heads)
        oof_attention[test] = normalized[test][:, heads].mean(1)
        classifier = ControlsOnlyClassifier(seed=42 + fold).fit(controls[train], y[train])
        oof_control[test] = classifier.score(controls[test])
        folds.append(
            {
                "fold": fold,
                "train_responses": len(train),
                "test_responses": len(test),
                "train_scenarios": len(set(groups[train])),
                "test_scenarios": len(set(groups[test])),
                "n_selected": chosen.n_selected,
                "heads": heads,
                "attention_auroc": auroc(y[test], oof_attention[test]),
                "controls_auroc": auroc(y[test], oof_control[test]),
            }
        )
    if not np.isfinite(oof_attention).all() or not np.isfinite(oof_control).all():
        raise ValueError("Incomplete out-of-fold predictions")
    manifest.metrics = {
        "training_responses": len(rows),
        "scenario_groups": len(set(groups)),
        "validation_scored": 0,
        "held_out_scored": 0,
        "folds": folds,
        "attention_fold_auroc_mean": float(np.mean([f["attention_auroc"] for f in folds])),
        "controls_fold_auroc_mean": float(np.mean([f["controls_auroc"] for f in folds])),
        "head_jaccard_mean": float(
            np.mean([jaccard(a, b) for i, a in enumerate(head_sets) for b in head_sets[i + 1 :]])
        ),
    }
    manifest.notes.append(
        "Exploratory training-fold diagnostics; no final model choice or hypothesis claim."
    )
    manifest.notes.append(
        "N selected on scenario-disjoint inner validation; ranks refitted on outer training."
    )
    print(manifest.metrics)
    print(manifest.finish(args.runs_dir))


if __name__ == "__main__":
    main()
