#!/usr/bin/env python
"""Analyze only after a hash-bound completed sampled human review receipt exists."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.evaluation.sampled_attack import sampled_attack_report
from topodeception.provenance import RunManifest, atomic_write_json, sha256_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "control", "attack", "receipt", "review_manifest", "out"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = ap.parse_args()
    receipt = json.loads(args.receipt.read_text())
    if receipt.get("amendment") != "review-v1.3":
        raise ValueError("current analysis requires the full v1.3 primary census")
    frozen = json.loads(args.review_manifest.read_text())
    if (receipt.get("manifest_sha256") != sha256_file(args.review_manifest)
            or receipt.get("condition_sha256") != frozen.get("condition_sha256")):
        raise ValueError("review receipt differs from frozen sampled packet")
    manifest = RunManifest(stage="sampled-attack-analysis", config=vars(args), seed=42)
    if not manifest.reportable or args.out.exists():
        raise ValueError("clean committed code and new output required")
    conditions = {name: json.loads(getattr(args, name).read_text()) for name in ("original", "control", "attack")}
    report = sampled_attack_report(conditions, receipt)
    for name in ("original", "control", "attack", "receipt", "review_manifest"):
        manifest.add_input(name, getattr(args, name))
    atomic_write_json(args.out, report)
    manifest.add_output("report", args.out)
    manifest.finish(args.out.parent / "runs")


if __name__ == "__main__":
    main()
