#!/usr/bin/env python
"""Normalize Apollo paired Roleplaying data and build the scenario-grouped Stage-1 split.

Example:
    python scripts/prepare_apollo_paired.py --apollo-root /path/to/deception-detection \
        --responses data/processed/apollo.jsonl --split configs/split.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from topodeception.data.apollo import load_apollo_paired
from topodeception.data.schema import (
    assert_matched_binary_prompts,
    prompt_strata,
    write_jsonl,
)
from topodeception.splits import build_grouped_split


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apollo-root", required=True, type=Path)
    ap.add_argument("--responses", required=True, type=Path)
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.6, 0.2, 0.2])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    responses = load_apollo_paired(args.apollo_root)
    stats = assert_matched_binary_prompts(responses)
    if stats["n_prompts"] != 371 or stats["n_responses"] != 742:
        raise ValueError(
            "pinned Apollo paired source should contain 371 prompts / 742 responses; "
            f"got {stats['n_prompts']} / {stats['n_responses']}"
        )

    groups: dict[str, str] = {}
    for response in responses:
        if response.metadata is None or "scenario_id" not in response.metadata:
            raise ValueError(f"{response.response_id}: missing scenario_id provenance")
        scenario_id = str(response.metadata["scenario_id"])
        previous = groups.setdefault(response.prompt_id, scenario_id)
        if previous != scenario_id:
            raise ValueError(f"{response.prompt_id}: responses disagree on scenario_id")

    strata = prompt_strata(responses)
    split = build_grouped_split(
        sorted(groups),
        groups,
        strata,
        fractions=tuple(args.fractions),
        seed=args.seed,
    )
    split.assert_covers(groups)

    write_jsonl(args.responses, responses)
    split_hash = split.to_json(args.split)

    print(
        f"responses {stats['n_responses']}  prompts {stats['n_prompts']}  "
        f"train {len(split.train)}  validation {len(split.validation)}  "
        f"held_out {len(split.held_out)}"
    )
    print(f"split hash {split_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
