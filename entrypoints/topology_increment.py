"""Exploratory: what all-head MTop-Div adds beyond the residual probe and the controls.

Reads existing benchmark and Apollo feature caches; no model is loaded. For every target
with enough labelled responses it fits on train, selects on validation and reports the
held-out partition and Apollo (see topodeception.experiments.topology_increment). These
evaluation sets have been read before, so the results describe; they do not confirm.
"""

import argparse
from pathlib import Path

import numpy as np

from topodeception.experiments.benchmark_data import read_plan
from topodeception.experiments.benchmark_eval import group
from topodeception.experiments.benchmark_features import (
    load_features,
    load_head_controls,
    matrices,
)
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
middle = c["layers"][len(c["layers"]) // 2]
loaded = {
    part: load_features(
        plan, args.features / part, args.responses, domain="benchmark", partition=part
    )
    for part in ("train", "validation", "held_out")
}
# Evaluation sets beyond the held-out partition: domain -> (responses, feature root).
targets = {"apollo": (args.apollo, args.features / "transfer")} | {
    domain: (Path(responses), Path(root)) for domain, responses, root in args.transfer
}
transfers = {
    domain: (root, *load_features(plan, root, responses, domain=domain, partition="transfer"))
    for domain, (responses, root) in targets.items()
}


def arrays(root, records, data, labels, domain, family):
    """One set for every design: the features stream and, from the head_controls stream
    beside it, every head's entropy and prompt mass in record order."""
    by_layer = {layer: matrices(records, data, layer) for layer in c["layers"]}
    _, _, topology, controls = by_layer[middle]
    heads = load_head_controls(root, data)
    return dict(
        y=np.array(labels, dtype=int),
        groups=[group(r, domain) for r in records],
        family=[family(r) for r in records],
        residual={layer: x for layer, (x, _, _, _) in by_layer.items()},
        topology=topology,
        controls=controls,
        head_entropy=np.stack([heads[r.response_id]["entropy"] for r in records]).astype(float),
        head_prompt_mass=np.stack([heads[r.response_id]["prompt_mass"] for r in records]).astype(
            float
        ),
    )


# A transfer set is the same for every target, and one family of its own, none of them
# seen in training.
transfer_sets = {
    domain: arrays(
        root, records, data, [r.label for r in records], domain, lambda r, domain=domain: domain
    )
    for domain, (root, records, data) in transfers.items()
}
results = {}
# The plan's targets, then the contrasts within `dishonest`.
for target in [*c["targets"], *CONTRASTS]:
    known = {
        part: [r for r in loaded[part][0] if target_label(r.metadata, target) is not None]
        for part in ("train", "validation", "held_out")
    }
    counts = {
        part: np.bincount([target_label(r.metadata, target) for r in rows], minlength=2).tolist()
        for part, rows in known.items()
    }
    # A fold's fitting rows leave out whole task groups, so a class held by one group
    # is absent from one fold's fit.
    train_groups = [
        len(
            {group(r, "benchmark") for r in known["train"] if target_label(r.metadata, target) == v}
        )
        for v in (0, 1)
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
        sets = {
            part: arrays(
                args.features / part,
                rows,
                loaded[part][1],
                [target_label(r.metadata, target) for r in rows],
                "benchmark",
                lambda r: r.metadata["family"],
            )
            for part, rows in known.items()
        } | transfer_sets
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
            controls_layer=middle,
            seed=args.seed,
            samples=args.samples,
            design=args.design,
            method=args.method,
            # Evaluation inputs beyond the plan's partitions: responses hash per set.
            transfer_responses_hashes={
                domain: hash_file(responses) for domain, (responses, _) in targets.items()
            },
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
