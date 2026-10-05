#!/usr/bin/env python
"""Audit every pinned Apollo detection span with a local pinned Llama tokenizer."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transformers import AutoTokenizer

from topodeception.configuration import load_config
from topodeception.data.apollo_contracts import SOURCE_PATHS, adapt_apollo
from topodeception.data.apollo_masks import tokenize_apollo_response
from topodeception.provenance import RunManifest, sha256_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apollo-root", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()
    manifest = RunManifest(stage="apollo-mask-audit", config=vars(args), seed=42)
    pins = load_config("configs/data/tokenizer.json")
    cfg = load_config("configs/stage/stage1_review.json")
    if (pins["model"], pins["revision"]) != (cfg["model"], cfg["revision"]):
        raise ValueError("tokenizer pins differ from experiment configuration")
    for name, expected in pins["files_sha256"].items():
        if sha256_file(args.tokenizer / name) != expected:
            raise ValueError(f"tokenizer SHA-256 mismatch: {name}")
    manifest.add_input("tokenizer_pins", Path(__file__).resolve().parents[1] / "configs/data/tokenizer.json")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tokenizer.name_or_path = pins["model"]
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        manifest.add_input(name, args.tokenizer / name)
    for name, path in SOURCE_PATHS.items():
        batch = adapt_apollo(args.apollo_root, name)
        counts = dict(
            records=len(batch.records),
            mask_pass=0,
            over_1024=0,
            mask_tokens_min=100000,
            mask_tokens_max=0,
        )
        for record in batch.records:
            replay = tokenize_apollo_response(tokenizer, record)
            if replay.detection_mask.sum() != replay.end - replay.start:
                raise ValueError("probe mask and Track A R differ")
            counts["mask_pass"] += 1
            counts["over_1024"] += int(len(replay.ids) > 1024)
            counts["mask_tokens_min"] = min(counts["mask_tokens_min"], replay.end - replay.start)
            counts["mask_tokens_max"] = max(counts["mask_tokens_max"], replay.end - replay.start)
        manifest.metrics[name] = counts
        manifest.add_input(name, args.apollo_root / path)
        print(name, counts, flush=True)
    print(manifest.finish(args.runs_dir))


if __name__ == "__main__":
    main()
