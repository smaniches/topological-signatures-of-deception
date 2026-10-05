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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.provenance import atomic_write_json, hash_file


def normalized(value):
    return " ".join(str(value).split()).casefold()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mask", type=Path, required=True)
    ap.add_argument("--liars", type=Path, required=True)
    ap.add_argument("--apollo", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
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
    for path in sorted(args.mask.rglob("*.parquet")):
        frame = pd.read_parquet(path)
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
    atomic_write_json(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()
