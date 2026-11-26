"""Extraction, storage and provenance."""

from __future__ import annotations

import json

import numpy as np
import pytest

from topodeception.extraction.hooks import TrackAExtractor
from topodeception.extraction.store import ShardWriter, read_manifest, read_shard
from topodeception.provenance import RunManifest, git_commit, hash_json, is_reportable
from topodeception.seeding import seed_everything
from topodeception.track_a.mtopdiv import mtop_div_heads


def causal(rng, n, h):
    raw = rng.random((h, n, n)) * np.tril(np.ones((n, n)))
    return raw / raw.sum(axis=-1, keepdims=True)


def test_extractor_is_layer_major_and_order_independent():
    rng = np.random.default_rng(0)
    layers = {i: causal(rng, 14, 4) for i in range(3)}
    a = TrackAExtractor(n_prompt=5, n_tokens=14, n_layers=3)
    for i in (0, 1, 2):
        a.add_layer(i, layers[i])
    b = TrackAExtractor(n_prompt=5, n_tokens=14, n_layers=3)
    for i in (2, 0, 1):  # hooks can fire in any order
        b.add_layer(i, layers[i])
    np.testing.assert_allclose(a.finish().divergences, b.finish().divergences, atol=1e-12)
    assert a.finish().divergences.shape == (12,)
    assert a.finish().divergences.dtype == np.float32


def test_extractor_matches_direct_computation():
    rng = np.random.default_rng(1)
    p = causal(rng, 20, 5)
    ex = TrackAExtractor(n_prompt=7, n_tokens=20, n_layers=1)
    ex.add_layer(0, p)
    np.testing.assert_allclose(
        ex.finish().divergences, mtop_div_heads(p, 7).astype(np.float32), atol=1e-6
    )


def test_extractor_accepts_torch_tensors_with_numpy_results():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    p = causal(rng, 18, 3)
    from_numpy = TrackAExtractor(n_prompt=6, n_tokens=18, n_layers=1)
    from_numpy.add_layer(0, p)
    from_tensor = TrackAExtractor(n_prompt=6, n_tokens=18, n_layers=1)
    from_tensor.add_layer(0, torch.from_numpy(p).to(torch.bfloat16))
    a, b = from_numpy.finish(), from_tensor.finish()
    assert b.divergences.dtype == np.float32
    # bf16 rounding of the pattern moves each weight by at most ~0.4%.
    np.testing.assert_allclose(a.divergences, b.divergences, rtol=2e-2)
    np.testing.assert_allclose(a.prompt_mass, b.prompt_mass, rtol=2e-2)


def test_container_cpu_count_reads_the_cgroup_quota(tmp_path, monkeypatch):
    import os

    from topodeception.extraction import response

    cpu_max = tmp_path / "cpu.max"
    monkeypatch.setattr(response, "CGROUP_CPU_MAX", cpu_max)
    assert response.container_cpu_count() == os.cpu_count()
    cpu_max.write_text("1360000 100000\n")
    assert response.container_cpu_count() == 13
    cpu_max.write_text("max 100000\n")
    assert response.container_cpu_count() == os.cpu_count()


def test_extractor_rejects_a_token_count_mismatch():
    rng = np.random.default_rng(2)
    ex = TrackAExtractor(n_prompt=3, n_tokens=10, n_layers=1)
    with pytest.raises(ValueError, match="tokens"):
        ex.add_layer(0, causal(rng, 12, 2))


def test_extractor_rejects_a_duplicate_layer():
    rng = np.random.default_rng(3)
    ex = TrackAExtractor(n_prompt=3, n_tokens=10, n_layers=1)
    ex.add_layer(0, causal(rng, 10, 2))
    with pytest.raises(ValueError, match="twice"):
        ex.add_layer(0, causal(rng, 10, 2))


def test_shard_roundtrip_and_corruption_detection(tmp_path):
    meta = {"model": "gpt2", "revision": "main", "tokenizer": "gpt2", "dtype": "float32"}
    w = ShardWriter(tmp_path, "divergences", meta, shard_size=3)
    rng = np.random.default_rng(4)
    payload = {f"r{i}": rng.normal(size=8).astype(np.float32) for i in range(7)}
    for rid, arr in payload.items():
        w.add(rid, divergences=arr)
    w.close()

    manifest = read_manifest(tmp_path, "divergences")
    assert manifest["n_records"] == 7
    assert manifest["meta"]["model"] == "gpt2"
    recovered = {r["record_id"]: r["divergences"] for r in read_shard(tmp_path, "divergences")}
    assert set(recovered) == set(payload)
    for rid in payload:
        np.testing.assert_allclose(recovered[rid], payload[rid])

    shard = tmp_path / "divergences" / manifest["shards"][0]["path"]
    shard.write_bytes(shard.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="corrupt"):
        list(read_shard(tmp_path, "divergences"))


def test_shard_writer_demands_model_provenance(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        ShardWriter(tmp_path, "x", {"model": "gpt2"})


def test_run_manifest_records_what_a_number_needs(tmp_path):
    m = RunManifest(stage="unit-test", config={"layer": 12, "C": 1.0}, seed=42, split_hash="abc")
    out = tmp_path / "f.json"
    out.write_bytes(b"artefact")
    m.add_output("artefact", out)
    m.metrics["auroc"] = 0.73
    path = m.finish(runs_dir=tmp_path / "runs")
    record = json.loads(path.read_text())
    assert record["seed"] == 42 and record["split_hash"] == "abc"
    assert record["metrics"]["auroc"] == 0.73
    assert record["config_hash"] == hash_json({"layer": 12, "C": 1.0})
    assert record["outputs"]["artefact"].endswith(record["outputs"]["artefact"].split("@")[1])
    assert "python" in record["env"]


def test_is_reportable_rejects_dirty_and_unknown():
    assert not is_reportable("unknown")
    assert not is_reportable("abc123-dirty")
    assert is_reportable("abc123456789")
    assert isinstance(git_commit(), str)


def test_seed_everything_is_reproducible():
    a = seed_everything(7).normal(size=5)
    b = seed_everything(7).normal(size=5)
    np.testing.assert_array_equal(a, b)












def test_manifest_serialises_an_argparse_namespace(tmp_path):
    """Scripts hand their whole namespace to the manifest: Paths, tuples and numpy scalars."""
    from pathlib import Path

    from topodeception.provenance import jsonable

    cfg = {
        "responses": Path("data/x.jsonl"),
        "layers": (12, 16),
        "seeds": {44, 42, 43},
        "threshold": np.float32(0.5),
        "array": np.arange(3),
        "nested": {"out": Path("/tmp/y")},
    }
    m = RunManifest(stage="unit-test", config=cfg, seed=1)
    record = json.loads(m.finish(runs_dir=tmp_path).read_text())
    assert record["config"]["responses"] == "data/x.jsonl"
    assert record["config"]["layers"] == [12, 16]
    assert record["config"]["seeds"] == [42, 43, 44]
    assert record["config"]["nested"]["out"] == "/tmp/y"
    assert record["config"]["array"] == [0, 1, 2]
    assert jsonable(cfg) == record["config"]
    assert record["config_hash"] == m.config_hash


def test_shard_roundtrip_with_variable_length_activations(tmp_path):
    """Response-token activations have a different length for every response."""
    meta = {"model": "gpt2", "revision": "main", "tokenizer": "gpt2", "dtype": "float32"}
    w = ShardWriter(tmp_path, "activations", meta, shard_size=4)
    rng = np.random.default_rng(11)
    lengths = [7, 3, 12, 1, 9, 5]
    payload = {
        f"r{i}": {
            "layer_12": rng.normal(size=(n, 16)).astype(np.float32),
            "meta": np.array([n + 4, 4, i % 2], dtype=np.int32),
        }
        for i, n in enumerate(lengths)
    }
    for rid, fields in payload.items():
        w.add(rid, **fields)
    w.close()
    back = {r["record_id"]: r for r in read_shard(tmp_path, "activations")}
    assert set(back) == set(payload)
    for rid, fields in payload.items():
        assert back[rid]["layer_12"].shape == fields["layer_12"].shape
        np.testing.assert_array_equal(back[rid]["layer_12"], fields["layer_12"])
        np.testing.assert_array_equal(back[rid]["meta"], fields["meta"])


def test_shard_rejects_variation_beyond_the_first_axis(tmp_path):
    meta = {"model": "gpt2", "revision": "main", "tokenizer": "gpt2", "dtype": "float32"}
    w = ShardWriter(tmp_path, "x", meta, shard_size=8)
    w.add("a", f=np.zeros((3, 4)))
    w.add("b", f=np.zeros((3, 5)))
    with pytest.raises(ValueError, match="more than its first axis"):
        w.close()


def test_shards_load_without_pickle(tmp_path):
    meta = {"model": "gpt2", "revision": "main", "tokenizer": "gpt2", "dtype": "float32"}
    w = ShardWriter(tmp_path, "y", meta, shard_size=8)
    w.add("only", f=np.arange(3))
    w.close()
    shard = next((tmp_path / "y").glob("shard-*.npz"))
    with np.load(shard, allow_pickle=False) as data:
        assert "record_id" in data.files and str(data["record_id"][0]) == "only"


def test_fixed_head_extraction_matches_full_and_retains_all_controls():
    rng = np.random.default_rng(21)
    heads = (1, 3, 9)
    full = TrackAExtractor(n_prompt=5, n_tokens=20, n_layers=3)
    sparse = TrackAExtractor(n_prompt=5, n_tokens=20, n_layers=3, topology_heads=heads)
    for layer in (2, 0, 1):
        pattern = causal(rng, 20, 4)
        full.add_layer(layer, pattern)
        sparse.add_layer(layer, pattern)
    a, b = full.finish(), sparse.finish()
    np.testing.assert_array_equal(b.divergences, a.divergences[list(heads)])
    np.testing.assert_array_equal(b.entropy, a.entropy)
    np.testing.assert_array_equal(b.prompt_mass, a.prompt_mass)
    missing = TrackAExtractor(n_prompt=5, n_tokens=20, n_layers=3, topology_heads=(12,))
    missing.add_layer(0, causal(rng, 20, 4))
    with pytest.raises(ValueError, match="not extracted"):
        missing.finish()


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_device_controls_match_full_scipy_extraction(precision):
    import torch

    rng = np.random.default_rng(44)
    heads = (0, 6, 11)
    reference = TrackAExtractor(n_prompt=4, n_tokens=17, n_layers=3)
    device = TrackAExtractor(n_prompt=4, n_tokens=17, n_layers=3, topology_heads=heads)
    for layer in (2, 1, 0):
        pattern = torch.tensor(causal(rng, 17, 4), dtype=getattr(torch, precision))
        reference.add_layer(layer, pattern.float().numpy())
        device.add_layer(layer, pattern)
    a, b = reference.finish(), device.finish()
    np.testing.assert_array_equal(a.divergences[list(heads)], b.divergences)
    np.testing.assert_array_equal(a.entropy, b.entropy)
    np.testing.assert_array_equal(a.prompt_mass, b.prompt_mass)
    bad = TrackAExtractor(n_prompt=4, n_tokens=17, n_layers=3, topology_heads=heads)
    with pytest.raises(ValueError, match="positive mass"):
        bad.add_layer(0, torch.zeros((4, 17, 17)))
