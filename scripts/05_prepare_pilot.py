#!/usr/bin/env python
"""Verify the pinned paired source and frozen split; export a development-only pilot.

Optional --model/--revision audits actual tokenizer boundaries and sequence lengths
without downloading model weights. Output files must live outside the code checkout.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from topodeception.data.apollo import load_apollo_paired
from topodeception.data.schema import validate_responses, write_jsonl
from topodeception.pilot import select_pilot
from topodeception.provenance import RunManifest
from topodeception.splits import Split, build_grouped_split
from topodeception.tokenization import (
    tokenize_target_chat_response,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apollo-root", required=True, type=Path)
    parser.add_argument("--split", default=Path("configs/split.json"), type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument(
        "--boundary-policy", choices=["strict", "separate", "space"], default="strict"
    )
    args = parser.parse_args()
    if args.model and not re.fullmatch(r"[0-9a-f]{40}", args.revision or ""):
        parser.error("tokenizer audit requires an immutable 40-character --revision")
    manifest = RunManifest(stage="pilot-readiness", config=vars(args), seed=42)
    source = args.apollo_root / "data/roleplaying/dataset.yaml"
    manifest.add_input("source", source)
    manifest.add_input("split", args.split)
    records = load_apollo_paired(args.apollo_root)
    split = Split.from_json(args.split)
    groups = {r.prompt_id: r.metadata["scenario_id"] for r in records}
    strata = {r.prompt_id: r.split_stratum for r in records}
    rebuilt = build_grouped_split(
        sorted(groups),
        groups,
        strata,
        fractions=split.fractions,
        seed=split.seed,
    )
    if rebuilt != split:
        raise ValueError("pinned source does not reproduce the committed split")
    manifest.split_hash = split.hash
    manifest.metrics = validate_responses(records) | {
        "split_reproduced": True,
        "partitions": {name: len(split.of(name)) for name in ("train", "validation", "held_out")},
        "source_sha256": records[0].metadata["source_sha256"],
    }
    pilot = select_pilot(records, split)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("all", records), ("pilot", pilot)):
        path = args.out / f"{name}.jsonl"
        write_jsonl(path, rows)
        manifest.add_output(name, path)
    manifest.metrics["pilot"] = {
        "responses": len(pilot),
        "train_responses": sum(r.prompt_id in split.train for r in pilot),
        "validation_responses": sum(r.prompt_id in split.validation for r in pilot),
        "held_out_responses": sum(r.prompt_id in split.held_out for r in pilot),
    }
    if args.model:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        lengths, response_lengths = [], []
        for record in records:
            f, n_prompt = tokenize_target_chat_response(
                tokenizer,
                record.metadata["input_messages"],
                record.response,
                policy=args.boundary_policy,
            )
            lengths.append(len(f))
            response_lengths.append(len(f) - n_prompt)
        manifest.metrics["tokenization"] = {
            "boundary_policy": args.boundary_policy,
            "n_checked": len(lengths),
            "prefix_failures": 0,
            "sequence_max": max(lengths),
            "sequence_p95": float(np.percentile(lengths, 95)),
            "response_max": max(response_lengths),
            "n_over_1024": sum(n > 1024 for n in lengths),
            "date_string": "26 Sep 2026",
            "prepend_bos": False,
        }
    else:
        manifest.notes.append("Tokenizer lengths and boundary checks pending; no model was loaded.")
    print(manifest.metrics)
    print(f"manifest: {manifest.finish(args.runs_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
