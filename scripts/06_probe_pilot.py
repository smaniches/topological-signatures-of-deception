#!/usr/bin/env python
"""Fit the ~100-response development probe pilot without scoring held-out data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from topodeception.data.schema import load_jsonl
from topodeception.extraction.store import read_manifest, read_shard
from topodeception.pilot import fit_probe_pilot
from topodeception.provenance import RunManifest
from topodeception.splits import Split


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--activations", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--layers", required=True, type=int, nargs="+")
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    split = Split.from_json(args.split)
    manifest = RunManifest(stage="probe-pilot", config=vars(args), seed=args.seed)
    manifest.split_hash = split.hash
    manifest.add_input("responses", args.responses)
    manifest.add_input("split", args.split)
    manifest.add_input("activations", args.activations / "activations/manifest.json")
    shard_meta = read_manifest(args.activations, "activations")
    records = list(load_jsonl(args.responses))
    rows = list(read_shard(args.activations, "activations"))
    activations = {row["record_id"]: row for row in rows}
    if len(activations) != len(rows):
        raise ValueError("duplicate activation IDs")
    manifest.metrics = fit_probe_pilot(
        records,
        activations,
        split,
        layers=args.layers,
        seed=args.seed,
    )
    manifest.notes.append(
        "Development validation results only; no Track A comparison or held-out claim."
    )
    manifest.notes.append(f"Extraction provenance: {shard_meta['meta']}")
    print(manifest.metrics)
    print(f"manifest: {manifest.finish(args.runs_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
