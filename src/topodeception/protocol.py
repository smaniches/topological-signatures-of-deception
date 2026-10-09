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


def assert_frozen_execution(config, path, execution, execution_path, tag):
    """Bind the fixed evaluation-state directory and analysis to the clean tag."""
    if execution.get("status") != "frozen":
        raise ValueError("execution configuration is still a draft")
    state = Path(execution["state_dir"])
    if not state.is_absolute():
        raise ValueError("execution state directory must be absolute")
    sha = assert_frozen_protocol(config, path, tag)
    root = Path(__file__).resolve().parents[2]
    relative = execution_path.resolve().relative_to(root)
    tagged = json.loads(subprocess.check_output(
        ["git", "show", f"{sha}:{relative.as_posix()}"], cwd=root, text=True
    ))
    if hash_json(tagged) != hash_json(execution):
        raise ValueError("execution configuration differs from the tag")
    from .provenance import sha256_file

    if sha256_file(path) != execution["analysis_sha256"]:
        raise ValueError("analysis configuration differs from the execution freeze")
    if path.resolve() != (root / execution["analysis_config"]).resolve():
        raise ValueError("execution is bound to a different analysis configuration")
    return sha
