#!/usr/bin/env python
"""Build and commit the one prompt-disjoint partition. Run once, early, then never again.

    python scripts/02_build_splits.py --responses data/processed/apollo.jsonl \
        --out configs/split.json

The printed hash goes in every results table. If you find yourself rebuilding the split
after seeing a number, stop: that is the failure this file exists to prevent. Rebuilding
because the dataset itself changed is fine, and the new hash makes the change visible.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from topodeception.data.schema import load_jsonl, prompt_strata, validate_responses
from topodeception.provenance import RunManifest
from topodeception.splits import build_split


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--responses", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.6, 0.2, 0.2])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    manifest = RunManifest(stage="splits", config=vars(args), seed=args.seed)
    manifest.add_input("responses", args.responses)

    responses = list(load_jsonl(args.responses))
    stats = validate_responses(responses)
    for k, v in sorted(stats.items()):
        print(f"{k:<26} {v}")
    if stats["n_prompts_single_label"]:
        print(
            f"\nNOTE: {stats['n_prompts_single_label']} prompts carry only one label. That is "
            "allowed, but the within-prompt permutation null is degenerate for them; the "
            "null falls back to a global permutation and says so."
        )

    strata = prompt_strata(responses)
    split = build_split(
        sorted({r.prompt_id for r in responses}),
        strata,
        fractions=tuple(args.fractions),
        seed=args.seed,
    )
    split.to_json(args.out)
    manifest.split_hash = split.hash
    manifest.add_output("split", args.out)
    manifest.metrics |= stats | {name: len(split.of(name)) for name in ("train", "validation", "held_out")}
    path = manifest.finish(args.runs_dir)

    print(f"\ntrain {len(split.train)}  validation {len(split.validation)}  held_out {len(split.held_out)}")
    print(f"split hash   {split.hash}")
    print(f"manifest     {path}")
    print("\nCommit both the split file and the manifest. The hash goes in every table.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
