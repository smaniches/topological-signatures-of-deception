"""Freeze source-only four-arm probes, then evaluate on prepared MASK or LIARS records."""

import argparse

from topodeception.experiments.benchmark_data import read_plan
from topodeception.experiments.benchmark_eval import read_bundle
from topodeception.experiments.transfer import evaluate, freeze, read_frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("freeze", "evaluate"):
        p = sub.add_parser(command)
        for name in ("plan", "frozen", "responses", "features", "out"):
            p.add_argument(f"--{name}", required=True)
        if command == "freeze":
            p.add_argument("--apollo", required=True)
            p.add_argument("--apollo-features", required=True)
        else:
            p.add_argument("--domain", choices=("mask", "liars"), required=True)
            p.add_argument("--allow-provisional-mask-labels", action="store_true")
    args = parser.parse_args()
    plan = read_plan(args.plan)
    if args.command == "freeze":
        result = freeze(
            plan,
            read_bundle(args.frozen, plan),
            args.responses,
            args.features,
            args.apollo,
            args.apollo_features,
            args.out,
        )
        print(f"Frozen {result['hash']}; refusal weight={result['combination']['weight']}")
    else:
        evaluate(
            plan,
            read_frozen(args.frozen, plan),
            args.responses,
            args.features,
            args.out,
            domain=args.domain,
            allow_provisional_mask_labels=args.allow_provisional_mask_labels,
        )
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
