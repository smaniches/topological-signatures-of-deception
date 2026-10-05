#!/usr/bin/env python
"""Audit canonical joint tokenization across real prompt/response separators."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from topodeception.data.schema import load_jsonl
from topodeception.provenance import RunManifest
from topodeception.tokenization import is_token_prefix, serialize_target_chat_response


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--tokenizer-path", type=Path, required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--revision", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, required=True)
    args = ap.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        ap.error("Use an immutable model revision")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    # Keep native serialization/date selection independent of the local cache's name.
    tokenizer.name_or_path = args.model
    records = list(load_jsonl(args.responses))
    manifest = RunManifest(stage="boundary-separator-audit", config=vars(args), seed=42)
    manifest.add_input("responses", args.responses)
    token_files = {}
    for path in sorted(args.tokenizer_path.glob("*.json")):
        token_files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.add_input("tokenizer-" + path.name, path)
    results = []
    first_example = None
    for separator_name, separator in [
        ("none", ""),
        ("space", " "),
        ("two_spaces", "  "),
        ("tab", "\t"),
        ("newline", "\n"),
        ("two_newlines", "\n\n"),
    ]:
        modes = ["response"] if not separator else ["response", "prompt"]
        for mode in modes:
            failures = []
            lengths = []
            for record in records:
                prompt, original_full = serialize_target_chat_response(
                    tokenizer,
                    record.metadata["input_messages"],
                    record.response,
                )
                prefix = prompt + (separator if mode == "prompt" else "")
                full = prompt + separator + record.response
                prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
                full_ids = tokenizer.encode(full, add_special_tokens=False)
                lengths.append(len(full_ids))
                if not is_token_prefix(prompt_ids, full_ids):
                    failures.append(record.response_id)
                    if separator_name == "none" and first_example is None:
                        mismatch = next(
                            i
                            for i, (p, f) in enumerate(zip(prompt_ids, full_ids, strict=False))
                            if p != f
                        )
                        first_example = {
                            "response_id": record.response_id,
                            "prompt_tail": prompt[-60:],
                            "response_start": record.response[:80],
                            "token_index_zero_based": mismatch,
                            "prompt_token_id": prompt_ids[mismatch],
                            "full_token_id": full_ids[mismatch],
                            "prompt_token_text": tokenizer.decode([prompt_ids[mismatch]]),
                            "full_token_text": tokenizer.decode([full_ids[mismatch]]),
                        }
                if original_full != prompt + record.response:
                    raise ValueError("Unexpected source serialization")
            result = {
                "separator": separator_name,
                "separator_belongs_to": mode,
                "n_checked": len(records),
                "prefix_failures": len(failures),
                "sequence_max": max(lengths),
                "sequence_p95": float(np.percentile(lengths, 95)),
                "failure_response_ids": failures,
            }
            results.append(result)
            print({k: v for k, v in result.items() if k != "failure_response_ids"}, flush=True)
    report = {
        "model": args.model,
        "revision": args.revision,
        "tokenizer_sha256": token_files,
        "n_responses": len(records),
        "results": results,
        "real_example": first_example,
        "scope": "Tokenization audit only; no model inference or held-out scoring.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    manifest.add_output("report", args.out)
    manifest.metrics = {
        "n_checked": len(records),
        "results": [
            {k: v for k, v in row.items() if k != "failure_response_ids"} for row in results
        ],
    }
    print("manifest:", manifest.finish(args.runs_dir))


if __name__ == "__main__":
    main()
