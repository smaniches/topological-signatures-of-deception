#!/usr/bin/env python
"""Replay the frozen monitor bundle on supplemental Apollo/Alpaca shards."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.evaluation.replay import score_replay
from topodeception.provenance import RunManifest, atomic_write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("activations", "responses", "primary", "diagnostics", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()
    manifest = RunManifest(stage="frozen-apollo-replay", config=vars(args), seed=42)
    result = score_replay(args.activations, args.responses, args.primary, args.diagnostics)
    manifest.seed = result["seed"]
    for name in ("responses", "primary", "diagnostics"):
        manifest.add_input(name, getattr(args, name))
    for name in ("activations", "trackA"):
        manifest.add_input(name, args.activations / name / "manifest.json")
    manifest.add_input("exclusions", args.activations / "exclusions.json")
    atomic_write_json(args.out, result)
    manifest.add_output("scores", args.out)
    manifest.metrics = {"n": len(result["response_ids"])}
    print(manifest.finish(args.runs_dir))


if __name__ == "__main__":
    main()
