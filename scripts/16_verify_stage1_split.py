#!/usr/bin/env python
"""Regenerate the pinned Stage1 split in memory and diff it without rewriting it."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.data.schema import assert_matched_binary_prompts, load_jsonl, prompt_strata
from topodeception.splits import Split, build_grouped_split


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("data/splits/stage1_v1.json"))
    ap.add_argument("--manifest", type=Path, default=Path("data/splits/stage1_v1.manifest.json"))
    ap.add_argument("--legacy-split", type=Path, default=Path("configs/split.json"))
    args = ap.parse_args()
    source = list(load_jsonl(args.responses))
    assert_matched_binary_prompts(source)
    groups = {}
    for r in source:
        group = r.metadata["scenario_id"]
        if groups.setdefault(r.prompt_id, group) != group:
            raise ValueError("inconsistent scenario grouping")
    recorded = Split.from_json(args.split)
    rebuilt = build_grouped_split(
        sorted(groups),
        groups,
        prompt_strata(source),
        fractions=recorded.fractions,
        seed=recorded.seed,
    )
    if rebuilt != recorded or Split.from_json(args.legacy_split) != recorded:
        raise ValueError("regenerated split or compatibility copy differs from pinned split")
    provenance = json.loads(args.manifest.read_text())
    if hashlib.sha256(args.split.read_bytes()).hexdigest() != provenance["sha256"]:
        raise ValueError("split SHA-256 mismatch")
    if hashlib.sha256(args.responses.read_bytes()).hexdigest() != provenance["responses_sha256"]:
        raise ValueError("response source SHA-256 mismatch")
    if rebuilt.hash != provenance["split_hash"]:
        raise ValueError("split assignment hash mismatch")
    print(f"PASS: regenerated split identical; SHA-256 {provenance['sha256']}")


if __name__ == "__main__":
    main()
