#!/usr/bin/env python
"""Replay the frozen monitor bundle on whole-response Stage 2 shards."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.data.schema import load_jsonl
from topodeception.evaluation.replay import score_stage2_replay
from topodeception.provenance import RunManifest, atomic_write_json, sha256_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("activations", "responses", "primary", "diagnostics", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--audit-manifest", type=Path)
    args = ap.parse_args()
    if any(r.dataset.startswith("mask:") for r in load_jsonl(args.responses)):
        if not args.audit_manifest:
            ap.error("MASK scoring requires a completed human audit manifest")
        audit = json.loads(args.audit_manifest.read_text())
        if not audit.get("complete") or audit["responses_sha256"] != sha256_file(args.responses):
            raise ValueError("MASK audit does not bind these responses")
    manifest = RunManifest(stage="frozen-stage2-replay", config=vars(args), seed=42)
    result = score_stage2_replay(args.activations, args.responses, args.primary, args.diagnostics)
    manifest.seed = result["seed"]
    if args.audit_manifest:
        manifest.add_input("human_audit_manifest", args.audit_manifest)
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
