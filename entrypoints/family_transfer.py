"""Exploratory: which task families give residual probes that transfer.

For each target, a probe per training family and one on all families, scored on every
held-out family, Apollo, MASK (also by subset) and LIARS (see
topodeception.experiments.family_transfer). Reads existing feature caches; no model is
loaded. Every evaluation set has been read before, so the results describe; they do not
confirm.
"""

import argparse
from pathlib import Path

from topodeception.experiments.analysis_sets import benchmark_sets, load
from topodeception.experiments.benchmark_data import read_plan
from topodeception.experiments.family_transfer import family_transfer
from topodeception.experiments.topology_increment import CONTRASTS, target_label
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
parser.add_argument(
    "--target",
    action="append",
    required=True,
    help="a plan target or contrast to fit; repeat for several",
)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--samples", type=int, required=True)
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()

plan = read_plan(args.plan)
known_targets = {*plan["config"]["targets"], *CONTRASTS}
if set(args.target) - known_targets:
    raise SystemExit(f"unknown target; choose from {sorted(known_targets)}")
partitions, transfer_sets, transfer_hashes = load(
    plan, args.features, args.responses, args.apollo, args.transfer, head_controls=False
)
results = {}
for target in args.target:
    print(f"fitting {target}", flush=True)
    sets = benchmark_sets(
        plan,
        partitions,
        lambda r, target=target: target_label(r.metadata, target),
        head_controls=False,
    )
    results[target] = family_transfer(sets | transfer_sets, seed=args.seed, samples=args.samples)
    atomic_write_json(
        args.out,
        dict(
            plan_hash=plan["hash"],
            responses_hash=hash_file(args.responses),
            project_commit=git_commit(),
            seed=args.seed,
            samples=args.samples,
            transfer_responses_hashes=transfer_hashes,
            interpretation=(
                "exploratory; every evaluation set was read before this analysis. Transfer "
                "sets are scored against their deception label for every target"
            ),
            results=results,
        ),
    )
for target, by_source in results.items():
    for source, r in by_source.items():
        if r["status"] != "fitted":
            print(f"{target:20s} {source:12s} {r['status']}")
            continue
        for probe, p in r["probes"].items():
            shown = " ".join(
                f"{cell}={e['point']:.2f}"
                for cell, e in p["evaluation"].items()
                if ":" not in cell or cell.startswith("mask:")
            )
            print(f"{target:20s} {source:12s} {probe:12s} {shown}")
