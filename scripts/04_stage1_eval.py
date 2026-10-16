#!/usr/bin/env python
"""Freeze development-only monitors, then score held-out once in a separate phase."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.evaluation.development import load_development, load_heldout
from topodeception.evaluation.final import evaluate_frozen_once, freeze_protocol_monitors
from topodeception.protocol import assert_frozen_execution
from topodeception.provenance import RunManifest, sha256_file
from topodeception.splits import Split


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["freeze", "evaluate"], required=True)
    ap.add_argument("--development-activations", type=Path)
    ap.add_argument("--heldout-activations", type=Path)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("data/splits/stage1_v1.json"))
    ap.add_argument("--config", type=Path, default=Path("configs/stage/stage1_review.json"))
    ap.add_argument("--execution-config", type=Path, default=Path("configs/stage/execution_v1_1.json"))
    ap.add_argument("--protocol-tag", required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads(args.config.read_text())
    execution = json.loads(args.execution_config.read_text())
    tag_sha = assert_frozen_execution(cfg, args.config, execution, args.execution_config, args.protocol_tag)
    split = Split.from_json(args.split)
    if split.hash != cfg["split_hash"]:
        raise ValueError("split differs from frozen protocol")
    if args.phase == "freeze" and (args.development_activations is None or args.heldout_activations is not None):
        ap.error("freeze requires development activations and forbids a held-out path")
    if args.phase == "evaluate" and (args.heldout_activations is None or args.development_activations is not None):
        ap.error("evaluate requires held-out activations and forbids development fitting inputs")
    manifest = RunManifest(stage=f"stage1-{args.phase}", config=cfg | vars(args), seed=cfg["primary_seed"])
    manifest.split_hash = split.hash
    manifest.notes.append(f"Frozen execution: {args.protocol_tag}@{tag_sha}")
    for name, path in (
        ("config", args.config), ("execution_config", args.execution_config),
        ("stage2_config", root / cfg["stage2_config"]),
        ("calibration_config", root / cfg["calibration_config"]),
        ("split", args.split), ("responses", args.responses),
    ):
        manifest.add_input(name, path)
    partition = "development" if args.phase == "freeze" else "heldout"
    features = args.development_activations if args.phase == "freeze" else args.heldout_activations
    for name in ("activations", "trackA"):
        path = features / name / "manifest.json"
        if args.phase == "freeze" and sha256_file(path) != execution["development_manifests_sha256"][name]:
            raise ValueError(f"development {name} is not the verified October 5 extraction")
        manifest.add_input(f"{partition}_{name}", path)
    if args.phase == "freeze":
        data = load_development(features, args.responses, split, layer=cfg["layer"], boundary_policy=cfg["boundary_policy"], config=cfg)
        bundle = freeze_protocol_monitors(data, cfg, tag_sha, execution["state_dir"], manifest)
        manifest.metrics = dict(seeds=sorted(bundle["monitors"]), heldout_accessed=False)
        print(f"manifest: {manifest.finish(args.runs_dir)}")
    else:
        def loader():
            return load_heldout(features, args.responses, split, layer=cfg["layer"], boundary_policy=cfg["boundary_policy"], config=cfg)

        result = evaluate_frozen_once(cfg, tag_sha, args.runs_dir, execution["state_dir"], loader, manifest)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
