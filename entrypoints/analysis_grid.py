"""Exploratory: run the analysis grid for one model's dataset.

Every named analysis and control design, under every fitting method, over every target, one file each under --out, then `summary.csv` with every number (see
topodeception.experiments.analysis_grid). Reads existing feature caches; no model is
loaded. Every evaluation set has been read before, so the results describe; they do not
confirm.
"""

import argparse
from pathlib import Path

from topodeception.experiments.analysis_grid import ANALYSES, run_grid
from topodeception.experiments.analysis_sets import controls_layer, load
from topodeception.experiments.benchmark_data import read_plan
from topodeception.experiments.topology_increment import DESIGNS
from topodeception.provenance import hash_file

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
parser.add_argument("--out", type=Path, required=True, help="directory for the grid's files")
parser.add_argument("--analyses", nargs="+", choices=list(ANALYSES), required=True)
parser.add_argument("--designs", nargs="+", choices=list(DESIGNS), required=True)
parser.add_argument("--samples", type=int, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--workers", type=int, required=True, help="grid cells fitted at once")
args = parser.parse_args()

plan = read_plan(args.plan)
partitions, transfer_sets, transfer_hashes = load(
    plan, args.features, args.responses, args.apollo, args.transfer, head_controls=True
)
inputs = dict(
    plan_hash=plan["hash"],
    responses_hash=hash_file(args.responses),
    transfer_responses_hashes=transfer_hashes,
    controls_layer=controls_layer(plan),
    interpretation=(
        "exploratory; every evaluation set was read before this analysis. Transfer sets "
        "are scored against their deception label for every target, so targets that mark "
        "the honest side of the benchmark are expected below 0.5 there"
    ),
)
print(
    run_grid(
        plan,
        partitions,
        transfer_sets,
        inputs,
        analyses=args.analyses,
        designs=args.designs,
        seed=args.seed,
        samples=args.samples,
        out=args.out,
        workers=args.workers,
    )
)
