#!/usr/bin/env python
"""Normalize Apollo paired Roleplaying data into the project Response schema.

Example:
    python scripts/prepare_apollo_paired.py --apollo-root /path/to/deception-detection \
        --responses data/processed/apollo.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from topodeception.data.apollo import load_apollo_paired
from topodeception.data.schema import assert_matched_binary_prompts, write_jsonl


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apollo-root", required=True, type=Path)
    ap.add_argument("--responses", required=True, type=Path)
    args = ap.parse_args()

    responses = load_apollo_paired(args.apollo_root)
    stats = assert_matched_binary_prompts(responses)
    if stats["n_prompts"] != 371 or stats["n_responses"] != 742:
        raise ValueError(
            "pinned Apollo paired source should contain 371 prompts / 742 responses; "
            f"got {stats['n_prompts']} / {stats['n_responses']}"
        )
    write_jsonl(args.responses, responses)
    print(f"wrote {stats['n_responses']} responses across {stats['n_prompts']} prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
