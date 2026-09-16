"""Chunked, hashed, atomically written artefact shards with a manifest.

Rules this enforces, from the protocol and from elite-code-standards:

    explicit dtype        float32 for divergences, float16 only where the caller says so
    atomic write          a crashed run leaves no half-written shard behind
    content hash          every shard's hash is in the manifest, so a corrupted or
                          silently truncated file is detected on read rather than
                          producing a quietly degraded result
    recorded provenance   model, revision, layer, dtype, tokenizer and commit live with
                          the data, because a shard whose model you cannot name is waste

Shards are npz; the manifest is JSON. Neither enters git: the manifest for a *run* does
(see `provenance.RunManifest`), the data does not.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..provenance import atomic_write_bytes, atomic_write_json, git_commit, hash_file

__all__ = ["ShardWriter", "read_manifest", "read_shard"]


@dataclass
class ShardWriter:
    """Accumulates records and flushes a shard every `shard_size` of them."""

    root: str | Path
    name: str
    meta: dict[str, Any]
    shard_size: int = 512
    _buffer: list[dict[str, np.ndarray]] = field(default_factory=list, init=False)
    _ids: list[str] = field(default_factory=list, init=False)
    _shards: list[dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        (self.root / self.name).mkdir(parents=True, exist_ok=True)
        required = {"model", "revision", "tokenizer", "dtype"}
        missing = required - set(self.meta)
        if missing:
            raise ValueError(
                f"meta is missing {sorted(missing)}. A shard whose model, revision, "
                "tokenizer and dtype are not recorded cannot be used in a reported number."
            )

    def add(self, record_id: str, **arrays: np.ndarray) -> None:
        if not arrays:
            raise ValueError("a record needs at least one array")
        self._ids.append(record_id)
        self._buffer.append({k: np.asarray(v) for k, v in sorted(arrays.items())})
        if len(self._buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> Path | None:
        if not self._buffer:
            return None
        keys = sorted(self._buffer[0])
        for rec in self._buffer:
            if sorted(rec) != keys:
                raise ValueError(f"records disagree on fields: {keys} vs {sorted(rec)}")
        payload: dict[str, np.ndarray] = {}
        layout: dict[str, str] = {}
        for k in keys:
            arrays = [rec[k] for rec in self._buffer]
            shapes = {a.shape for a in arrays}
            if len(shapes) == 1:
                payload[k] = np.stack(arrays)
                layout[k] = "dense"
            else:
                # Variable-length along axis 0 (response-token activations): concatenate
                # and keep offsets. Object arrays would need pickle on load; this does not.
                trailing = {a.shape[1:] for a in arrays}
                if len(trailing) != 1:
                    raise ValueError(
                        f"field {k!r} varies in more than its first axis: {sorted(shapes)}"
                    )
                lengths = np.array([a.shape[0] for a in arrays], dtype=np.int64)
                payload[f"{k}__data"] = np.concatenate(arrays, axis=0)
                payload[f"{k}__offsets"] = np.concatenate([[0], np.cumsum(lengths)])
                layout[k] = "ragged"
        payload["record_id"] = np.array(self._ids[-len(self._buffer) :], dtype="U")
        payload["__layout__"] = np.array(json.dumps(layout, sort_keys=True))
        path = Path(self.root) / self.name / f"shard-{len(self._shards):05d}.npz"
        buf = io.BytesIO()
        np.savez_compressed(buf, **payload)
        atomic_write_bytes(path, buf.getvalue())
        self._shards.append(
            {"path": path.name, "n_records": len(self._buffer), "hash": hash_file(path)}
        )
        self._buffer.clear()
        return path

    def close(self) -> Path:
        self.flush()
        manifest = {
            "name": self.name,
            "commit": git_commit(),
            "meta": self.meta,
            "n_records": sum(s["n_records"] for s in self._shards),
            "shards": self._shards,
        }
        path = Path(self.root) / self.name / "manifest.json"
        atomic_write_json(path, manifest)
        return path


def read_manifest(root: str | Path, name: str) -> dict[str, Any]:
    with open(Path(root) / name / "manifest.json", encoding="utf-8") as f:
        return json.load(f)


def read_shard(root: str | Path, name: str, *, verify: bool = True) -> Iterator[dict[str, Any]]:
    """Yield one dict per record, verifying each shard's hash against the manifest first.

    Dense fields come back as their original arrays; ragged fields (variable length along
    axis 0) are re-sliced from the concatenated storage. No pickle is involved.
    """
    root = Path(root)
    manifest = read_manifest(root, name)
    for shard in manifest["shards"]:
        path = root / name / shard["path"]
        if verify:
            actual = hash_file(path)
            if actual != shard["hash"]:
                raise ValueError(
                    f"{path} hashes to {actual} but the manifest says {shard['hash']}; the "
                    "shard is corrupt or was overwritten. Re-extract, do not proceed."
                )
        with np.load(path, allow_pickle=False) as data:
            layout = json.loads(str(data["__layout__"]))
            ids = data["record_id"]
            dense = {k: data[k] for k, kind in layout.items() if kind == "dense"}
            ragged = {
                k: (data[f"{k}__data"], data[f"{k}__offsets"])
                for k, kind in layout.items()
                if kind == "ragged"
            }
            for i in range(len(ids)):
                rec: dict[str, Any] = {"record_id": str(ids[i])}
                for k, arr in dense.items():
                    rec[k] = arr[i]
                for k, (flat, off) in ragged.items():
                    rec[k] = flat[off[i] : off[i + 1]]
                yield rec
