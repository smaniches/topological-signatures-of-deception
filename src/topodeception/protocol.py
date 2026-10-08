"""Verify the clean protocol tag without reading evaluation data."""

import json
import subprocess
from pathlib import Path

from .provenance import hash_json


def assert_frozen_protocol(config, path, tag):
    """Reject drafts, code drift and config drift before loading held-out shards."""
    if config.get("status") != "frozen":
        raise ValueError("protocol configuration is still a draft; review and tag it first")
    root = Path(__file__).resolve().parents[2]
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
