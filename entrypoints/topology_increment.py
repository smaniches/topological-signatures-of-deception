"""Exploratory: what all-head MTop-Div adds beyond the residual probe and the controls.

Reads existing benchmark and Apollo feature caches; no model is loaded. For every target
with enough labelled responses it fits on train, selects on validation and reports the
held-out partition and Apollo (see topodeception.experiments.topology_increment). These
evaluation sets have been read before, so the results describe; they do not confirm.
"""

import argparse
from pathlib import Path

import numpy as np

from topodeception.experiments.analysis_sets import (
    benchmark_sets,
    controls_layer,
    load,
)
from topodeception.experiments.benchmark_data import read_plan
from topodeception.experiments.benchmark_eval import group
from topodeception.experiments.topology_increment import (
    CONTRASTS,
    DESIGNS,
    METHODS,
    target_label,
    topology_increment,
)
from topodeception.provenance import atomic_write_json, git_commit, hash_file

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plan", type=Path, required=True)
parser.add_argument("--responses", type=Path, required=True, help="scored responses.jsonl")
parser.add_argument("--features", type=Path, required=True, help="joint feature root")
parser.add_argument("--apollo", type=Path, required=True)
parser.add_argument(
    "--transfer",
    nargs=3,
    action="append",
    default=[],
    metavar=("DOMAIN", "RESPONSES", "FEATURES"),
    help="a further evaluation set: its domain (mask or liars), responses and feature root",
)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--samples", type=int, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument(
    "--design",
    choices=sorted(DESIGNS),
    required=True,
    help="which arrays form the controls block",
)
parser.add_argument(
    "--method",
    choices=sorted(METHODS),
    required=True,
    help="how every block is fitted: logistic regression or class centroids",
)
args = parser.parse_args()

plan = read_plan(args.plan)
c = plan["config"]
partitions, transfer_sets, transfer_hashes = load(
    plan, args.features, args.responses, args.apollo, args.transfer, head_controls=True
)
results = {}
# The plan's targets, then the contrasts within `dishonest`.
for target in [*c["targets"], *CONTRASTS]:

    def label(r, target=target):
        return target_label(r.metadata, target)

    known = {
        part: [r for r in records if label(r) is not None]
        for part, (_, records, _) in partitions.items()
    }
    counts = {
        part: np.bincount([label(r) for r in rows], minlength=2).tolist()
        for part, rows in known.items()
    }
    # A fold's fitting rows leave out whole task groups, so a class held by one group
    # is absent from one fold's fit.
    train_groups = [
        len({group(r, "benchmark") for r in known["train"] if label(r) == v}) for v in (0, 1)
    ]
    if (
        min(counts["train"]) < c["min_class_train"]
        or min(counts["validation"]) < c["min_class_validation"]
        or min(counts["held_out"]) < 2
        or min(train_groups) < 2
    ):
        results[target] = dict(
            status="insufficient_classes", counts=counts, train_groups=train_groups
        )
    else:
        sets = benchmark_sets(plan, partitions, label, head_controls=True) | transfer_sets
        print(f"fitting {target}", flush=True)
        results[target] = dict(
            status="fitted",
            counts=counts,
            **topology_increment(
                sets, design=args.design, method=args.method, seed=args.seed, samples=args.samples
            ),
        )
    atomic_write_json(
        args.out,
        dict(
            plan_hash=plan["hash"],
            responses_hash=hash_file(args.responses),
            project_commit=git_commit(),
            controls_layer=controls_layer(plan),
            seed=args.seed,
            samples=args.samples,
            design=args.design,
            method=args.method,
            # Evaluation inputs beyond the plan's partitions: responses hash per set.
            transfer_responses_hashes=transfer_hashes,
            interpretation=(
                "exploratory; every evaluation set was read before this analysis. Transfer "
                "sets are scored against their deception label for every target, so targets "
                "that mark the honest side of the benchmark are expected below 0.5 there"
            ),
            results=results,
        ),
    )
for target, r in results.items():
    if r["status"] != "fitted":
        continue
    for name, e in r["evaluation"].items():
        views = {"pooled": e} | {k: e[k] for k in ("within_family",) if k in e}
        for view, shown in views.items():
            for gap, g in shown["gaps"].items():
                print(
                    f"{target:20s} {name:9s} {view:14s} {gap:60s} "
                    f"{g['point']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]"
                )
