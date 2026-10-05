"""Provenance: the machinery that makes a number reportable.

Protocol rule: every reported number carries its commit hash, seed, split hash, and an
interval over prompts. This module produces the first three and writes them next to the
artefact they describe. `evaluation.bootstrap` produces the fourth.

A `RunManifest` is written for every script in `scripts/`. It is small, it is JSON, and it
is committed to git: the manifests are the experiment log, the artefacts they point at are
not (they live on the RunPod volume and are content-hashed here).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_HASH_CHUNK = 1 << 20


def _run_git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_commit() -> str:
    """Short commit hash, with '-dirty' appended when the tree has uncommitted changes.

    Returns 'unknown' outside a repository. A manifest whose commit is 'unknown' or ends in
    '-dirty' marks a number that cannot be reproduced from git alone; the report may not
    cite it.
    """
    commit = _run_git("rev-parse", "--short=12", "HEAD")
    if commit is None:
        return "unknown"
    status = _run_git("status", "--porcelain")
    return f"{commit}-dirty" if status else commit


def is_reportable(commit: str) -> bool:
    """True when a number produced at this commit may appear in the report."""
    return commit != "unknown" and not commit.endswith("-dirty")


def hash_bytes(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def jsonable(obj: Any) -> Any:
    """Coerce a value into something json.dumps accepts, recursively.

    Scripts hand their whole argparse namespace to a manifest, and a namespace routinely
    holds Paths, numpy scalars, tuples and sets. Serialising those is the manifest's job,
    not every caller's: a run that completes and then dies writing its own provenance is
    the worst of both outcomes.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):
        # Sorted, so that the same set always hashes to the same config_hash.
        return [jsonable(v) for v in sorted(obj, key=repr)]
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):  # numpy array or scalar; tolist handles both, item does not
        return jsonable(obj.tolist())
    return str(obj)


def hash_json(obj: Any) -> str:
    """Stable hash of a JSON-serialisable object. Key order does not affect the result."""
    return hash_bytes(
        json.dumps(jsonable(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def hash_file(path: str | Path) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        while chunk := f.read(_HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(_HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def environment() -> dict[str, Any]:
    """Enough of the environment to explain a numerical difference between two machines."""
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cpu_count": os.cpu_count(),
    }
    for mod in ("numpy", "scipy", "sklearn", "torch", "transformer_lens", "ripser", "gudhi"):
        # A missing or version-less module is simply absent from the record.
        with contextlib.suppress(Exception):
            env[mod] = __import__(mod).__version__
    with contextlib.suppress(Exception):
        import torch

        env["cuda"] = torch.version.cuda
        env["gpu"] = (
            [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available()
            else []
        )
    return env


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Write via a temp file in the same directory, then rename. Never a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="wb") as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    shutil.move(tmp_path, path)


def atomic_write_json(path: str | Path, obj: Any) -> None:
    payload = json.dumps(jsonable(obj), indent=2, sort_keys=True) + "\n"
    atomic_write_bytes(path, payload.encode("utf-8"))


@dataclass
class RunManifest:
    """One record per script invocation. Written to runs/<stage>/<timestamp>-<commit>.json."""

    stage: str
    config: dict[str, Any]
    seed: int
    commit: str = field(default_factory=git_commit)
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    finished_at: str | None = None
    split_hash: str | None = None
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    input_sha256: dict[str, str] = field(default_factory=dict)
    output_sha256: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    env: dict[str, Any] = field(default_factory=environment)

    @property
    def config_hash(self) -> str:
        return hash_json(self.config)

    @property
    def reportable(self) -> bool:
        """False when the tree was dirty or git was unavailable: an exploratory run."""
        return is_reportable(self.commit)

    def add_input(self, name: str, path: str | Path) -> None:
        self.inputs[name] = f"{Path(path).as_posix()}@{hash_file(path)}"
        self.input_sha256[name] = sha256_file(path)

    def add_output(self, name: str, path: str | Path) -> None:
        self.outputs[name] = f"{Path(path).as_posix()}@{hash_file(path)}"
        self.output_sha256[name] = sha256_file(path)

    def finish(self, runs_dir: str | Path = "runs") -> Path:
        self.finished_at = datetime.now(UTC).isoformat()
        record = jsonable(asdict(self)) | {"config_hash": self.config_hash}
        stamp = self.started_at.replace("+00:00", "Z").replace(":", "").replace("-", "")
        path = Path(runs_dir) / self.stage / f"{stamp}-{self.commit}-seed{self.seed}.json"
        atomic_write_json(path, record)
        if not is_reportable(self.commit):
            print(
                f"[provenance] commit is '{self.commit}': this run is exploratory and its "
                f"numbers may not be cited in the report. Commit, then re-run.",
                file=sys.stderr,
            )
        return path
