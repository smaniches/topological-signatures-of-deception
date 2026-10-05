#!/usr/bin/env python
"""Final direct-augmentation comparison, only after a frozen protocol tag.

Development diagnostics: scripts/10_augmentation_development.py.
This runner never fits a score stacker or selects using held-out examples.
"""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.evaluation.credibility import paired_gap_credibility
from topodeception.evaluation.development import load_development, load_heldout
from topodeception.probe.augmented import fit_augmented_probe
from topodeception.provenance import RunManifest, atomic_write_json, hash_json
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
    x, index = data.tokens(data.train)
    fit = fit_augmented_probe(
        x,
        index,
        data.topology[data.train],
        data.labels[data.train],
        data.groups[data.train],
        layer=cfg["layer"],
        C=cfg["C"],
        n_max=cfg["n_max"],
        n_folds=cfg["n_folds"],
        seed=seed,
        progress=True,
    )
    monitor = args.monitor_dir / f"{tag_sha}.npz"
    fit.save_primary(
        monitor,
        {
            "protocol_commit": tag_sha,
            "configuration": cfg,
            "topology_normalization": "divergence / response_mask_length",
        },
    )
    manifest.add_output("frozen_monitors", monitor)
    marker.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation marks consumption before any held-out features are read.
    with marker.open("x") as stream:
        json.dump({"protocol_commit": tag_sha, "started_at": manifest.started_at}, stream)
    held = load_heldout(
        args.heldout_activations,
        args.responses,
        split,
        layer=cfg["layer"],
        boundary_policy=cfg["boundary_policy"],
    )
    xe, ie = held.tokens(np.ones(len(held.ids), dtype=bool))
    baseline, augmented = fit.score(xe, ie, held.topology)
    result = paired_gap_credibility(
        held.labels,
        baseline,
        augmented,
        held.groups,
        recovery_fraction=cfg["recovery_fraction"],
        credibility=cfg["credibility"],
        n_draws=cfg["n_draws"],
        seed=seed,
    )
    predictions = args.runs_dir / "stage1-final" / f"{tag_sha}.predictions.json"
    atomic_write_json(
        predictions,
        {
            "response_ids": held.ids,
            "groups": held.groups,
            "labels": held.labels,
            "probe": baseline,
            "probe_plus_topology": augmented,
        },
    )
    manifest.add_output("heldout_predictions", predictions)
    for partition, root in (
        ("development", args.development_activations),
        ("heldout", args.heldout_activations),
    ):
        for name in ("activations", "trackA"):
            manifest.add_input(f"{partition}_{name}", root / name / "manifest.json")
    manifest.metrics = asdict(result) | {"selected_heads": fit.selected_heads.tolist()}
    print(json.dumps(manifest.metrics, indent=2))
    print(f"manifest: {manifest.finish(args.runs_dir)}")


if __name__ == "__main__":
    main()
