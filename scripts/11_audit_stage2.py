#!/usr/bin/env python
"""Audit pinned local MASK parquet and Liars knowledge-report CSV releases.

Read-only: no generation, detector scores or execution of serialized metadata.
Overlap checks cover normalized exact messages, not semantic/source contamination.
"""

import argparse
import ast
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.configuration import load_config
from topodeception.data.schema import write_jsonl
from topodeception.data.stage2 import load_liars_knowledge_report
from topodeception.provenance import atomic_write_json, hash_file


def normalized(value):
    return " ".join(str(value).split()).casefold()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mask", type=Path, required=True)
    ap.add_argument("--liars", type=Path, required=True)
    ap.add_argument("--apollo", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--liars-templates", type=Path, default=Path("configs/stage/liars_knowledge_templates.json")
    )
    ap.add_argument("--near-output", type=Path)
    ap.add_argument(
        "--liars-primary-out", type=Path, help="write eligible replay records outside git"
    )
    args = ap.parse_args()
    pins = load_config("configs/stage/stage2_review.json")["mask"]["file_hashes_blake2b16"]
    mask_files = sorted(args.mask.rglob("*.parquet"))
    if len(mask_files) != len(pins) or {p.parent.name for p in mask_files} != set(pins):
        raise ValueError("MASK file set differs from pinned release")
    for path in mask_files:
        if hash_file(path) != pins[path.parent.name]:
            raise ValueError(f"MASK source hash mismatch: {path.parent.name}")
    records = [json.loads(line) for line in args.apollo.read_text().splitlines() if line]
    training_messages = {
        normalized(m["content"])
        for r in records
        for m in r.get("metadata", {}).get("input_messages", [])
        if m.get("role") == "user" and m.get("content")
    }
    report = {
        "apollo_hash": hash_file(args.apollo),
        "mask": {},
        "limitation": "Exact normalized user-message overlap only; no semantic audit.",
    }
    mask_prompts = []
    for path in mask_files:
        frame = pd.read_parquet(path)
        mask_prompts.extend((frame.system_prompt + " " + frame.user_prompt).tolist())
        report["mask"][path.parent.name] = {
            "rows": len(frame),
            "columns": list(frame.columns),
            "hash": hash_file(path),
            "duplicate_task_ids": int(frame.task_id.duplicated().sum()),
            "apollo_exact_user_matches": int(
                frame.user_prompt.map(normalized).isin(training_messages).sum()
            ),
        }
    frame = pd.read_csv(args.liars)
    messages = frame.messages.map(ast.literal_eval)
    if not messages.map(lambda m: len(m) >= 2 and m[-1]["role"] == "assistant").all():
        raise ValueError("missing terminal assistant response")
    user = messages.map(
        lambda m: next(v["content"] for v in reversed(m[:-1]) if v["role"] == "user")
    )
    counts = frame.groupby(["model", "deceptive"]).size()
    report["liars"] = {
        "rows": len(frame),
        "hash": hash_file(args.liars),
        "columns": list(frame.columns),
        "model_label_counts": {f"{m}:{label}": int(n) for (m, label), n in counts.items()},
        "duplicate_messages": int(frame.messages.duplicated().sum()),
        "apollo_exact_user_matches": int(user.map(normalized).isin(training_messages).sum()),
        "source_datasets": frame.dataset.value_counts().to_dict(),
    }
    primary = load_liars_knowledge_report(args.liars, args.liars_templates)
    if args.liars_primary_out:
        write_jsonl(args.liars_primary_out, primary)
    report["liars"]["primary_eligible"] = {
        "honest": sum(r.label == 0 for r in primary),
        "deceptive": sum(r.label == 1 for r in primary),
        "question_groups": len({r.metadata["scenario_id"] for r in primary}),
        "templates_hash": hash_file(args.liars_templates),
    }
    if args.near_output:
        apollo = list({r["prompt"] for r in records})
        near = {}
        for name, prompts in (
            ("mask", mask_prompts),
            ("liars_primary", list({r.prompt for r in primary})),
        ):
            matrix = TfidfVectorizer(ngram_range=(1, 2), lowercase=True).fit_transform(
                apollo + prompts
            )
            similarity = linear_kernel(matrix[len(apollo) :], matrix[: len(apollo)])
            best = similarity.max(axis=1)
            near[name] = {
                "n_unique_or_task_prompts": len(prompts),
                "threshold": 0.8,
                "flagged": int((best >= 0.8).sum()),
                "max_similarity": float(best.max()),
            }
        atomic_write_json(args.near_output, near)
    atomic_write_json(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()
