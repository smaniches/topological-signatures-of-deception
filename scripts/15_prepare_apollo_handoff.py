#!/usr/bin/env python
"""Normalize the pinned Apollo handoff, retain exclusions and create separate splits."""

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.data.apollo_contracts import SOURCE_COMMIT, SOURCE_PATHS, adapt_apollo
from topodeception.data.schema import prompt_strata, write_jsonl
from topodeception.provenance import RunManifest, atomic_write_json
from topodeception.splits import build_grouped_split


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apollo-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()
    manifest = RunManifest(stage="apollo-handoff", config=vars(args), seed=42)
    manifest.notes.append(
        f"Pinned upstream {SOURCE_COMMIT}; no generation, features or detector scores."
    )
    for dataset in SOURCE_PATHS:
        result = adapt_apollo(args.apollo_root, dataset)
        path = args.out / f"{dataset}.jsonl"
        write_jsonl(path, result.records)
        excluded = args.out / f"{dataset}.exclusions.json"
        atomic_write_json(excluded, result.exclusions)
        manifest.add_input(dataset, args.apollo_root / SOURCE_PATHS[dataset])
        manifest.add_output(dataset, path)
        manifest.add_output(f"{dataset}_exclusions", excluded)
        roles = {r.metadata["partition_role"] for r in result.records}
        summary = dict(
            n=len(result.records),
            excluded=len(result.exclusions),
            honest=sum(r.label == 0 for r in result.records),
            deceptive=sum(r.label == 1 for r in result.records),
            roles=sorted(roles),
            source_sha256=result.source_sha256,
        )
        if roles == {"grouped"}:
            groups = {
                r.prompt_id: r.metadata.get("scenario_id", r.prompt_id) for r in result.records
            }
            strata = prompt_strata(result.records)
            # Labels can vary between questions from the same scenario. Stratify groups
            # by their union of labels so all scenario variants remain indivisible.
            group_labels = {}
            for r in result.records:
                group_labels.setdefault(groups[r.prompt_id], set()).add(r.label)
            strata = {pid: str(sorted(group_labels[group])) for pid, group in groups.items()}
            split = build_grouped_split(sorted(groups), groups, strata)
            split_path = args.out / f"{dataset}.split.json"
            split.to_json(split_path)
            manifest.add_output(f"{dataset}_split", split_path)
            summary.update(
                split_hash=split.hash,
                split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest(),
            )
        manifest.metrics[dataset] = summary
        print(dataset, summary)
    print(manifest.finish(args.runs_dir))


if __name__ == "__main__":
    main()
