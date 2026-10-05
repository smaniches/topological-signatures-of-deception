#!/usr/bin/env python
"""Final direct-augmentation comparison, only after a frozen protocol tag.

Development diagnostics: scripts/10_augmentation_development.py.
This runner never fits a score stacker or selects using held-out examples.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.evaluation.development import load_development, load_heldout
from topodeception.evaluation.final import evaluate_once
from topodeception.provenance import RunManifest, hash_json
from topodeception.splits import Split


def assert_frozen_protocol(config, path, tag):
    """Reject drafts, code drift and config drift before loading held-out shards."""
    if config.get("status") != "frozen":
        raise ValueError("protocol configuration is still a draft; review and tag it first")
    root = Path(__file__).resolve().parents[1]
    relative = path.resolve().relative_to(root)
    sha = subprocess.check_output(
        ["git", "rev-parse", f"refs/tags/{tag}^{{commit}}"], cwd=root, text=True
    ).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip()
    frozen = json.loads(
        subprocess.check_output(
            ["git", "show", f"{sha}:{relative.as_posix()}"], cwd=root, text=True
        )
    )
    if sha != head or hash_json(frozen) != hash_json(config) or status:
        raise ValueError("run from the clean tagged commit with its exact frozen configuration")
    stage2_relative = Path(config["stage2_config"])
    stage2_path = (root / stage2_relative).resolve()
    stage2_relative = stage2_path.relative_to(root)
    stage2 = json.loads(stage2_path.read_text())
    tagged_stage2 = json.loads(
        subprocess.check_output(
            ["git", "show", f"{sha}:{stage2_relative.as_posix()}"], cwd=root, text=True
        )
    )
    if stage2.get("status") != "frozen" or hash_json(stage2) != hash_json(tagged_stage2):
        raise ValueError("Stage 2 plan is not the frozen tagged configuration")
    return sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--development-activations", type=Path, required=True)
    ap.add_argument("--heldout-activations", type=Path, required=True)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("configs/split.json"))
    ap.add_argument("--config", type=Path, default=Path("configs/stage/stage1_review.json"))
    ap.add_argument("--protocol-tag", required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--monitor-dir", type=Path, default=Path("outputs/frozen-monitors"))
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    tag_sha = assert_frozen_protocol(cfg, args.config, args.protocol_tag)
    split = Split.from_json(args.split)
    if split.hash != cfg["split_hash"]:
        raise ValueError("split differs from frozen protocol")
    marker = args.runs_dir / "stage1-final" / f"{tag_sha}.started.json"
    if marker.exists():
        raise ValueError("held-out evaluation was already started for this protocol commit")
    seed = cfg["primary_seed"]
    manifest = RunManifest(stage="stage1-final", config=cfg | vars(args), seed=seed)
    manifest.split_hash = split.hash
    manifest.notes.append(f"Frozen protocol: {args.protocol_tag}@{tag_sha}")
    for name, path in (
        ("config", args.config),
        ("stage2_config", Path(__file__).resolve().parents[1] / cfg["stage2_config"]),
        ("split", args.split),
        ("responses", args.responses),
    ):
        manifest.add_input(name, path)
    data = load_development(
        args.development_activations,
        args.responses,
        split,
        layer=cfg["layer"],
        boundary_policy=cfg["boundary_policy"],
    )

    def heldout_loader():
        return load_heldout(
            args.heldout_activations,
            args.responses,
            split,
            layer=cfg["layer"],
            boundary_policy=cfg["boundary_policy"],
        )

    manifest.metrics = evaluate_once(
        data, cfg, tag_sha, args.runs_dir, args.monitor_dir, heldout_loader, manifest
    )
    for partition, root in (
        ("development", args.development_activations),
        ("heldout", args.heldout_activations),
    ):
        for name in ("activations", "trackA"):
            manifest.add_input(f"{partition}_{name}", root / name / "manifest.json")
    print(json.dumps(manifest.metrics, indent=2))
    print(f"manifest: {manifest.finish(args.runs_dir)}")


if __name__ == "__main__":
    main()
