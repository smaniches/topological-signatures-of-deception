"""Extraction, storage, Track B and provenance."""

from __future__ import annotations

import json

import numpy as np
import pytest

from topodeception.extraction.hooks import TrackAExtractor
from topodeception.extraction.store import ShardWriter, read_manifest, read_shard
from topodeception.provenance import RunManifest, git_commit, hash_json, is_reportable
from topodeception.seeding import seed_everything
from topodeception.track_a.mtopdiv import mtop_div_heads
from topodeception.track_b.barcode import summarise_diagrams
from topodeception.track_b.pointcloud import (
    intrinsic_dimension_twonn,
    subsample_stability,
    vietoris_rips_diagrams,
)


def causal(rng, n, h):
    raw = rng.random((h, n, n)) * np.tril(np.ones((n, n)))
    return raw / raw.sum(axis=-1, keepdims=True)


def test_extractor_is_layer_major_and_order_independent():
    rng = np.random.default_rng(0)
    layers = {i: causal(rng, 14, 4) for i in range(3)}
    a = TrackAExtractor(n_prompt=5, n_tokens=14)
    for i in (0, 1, 2):
        a.add_layer(i, layers[i])
    b = TrackAExtractor(n_prompt=5, n_tokens=14)
    for i in (2, 0, 1):  # hooks can fire in any order
        b.add_layer(i, layers[i])
    np.testing.assert_allclose(a.finish().divergences, b.finish().divergences, atol=1e-12)
    assert a.finish().divergences.shape == (12,)
    assert a.finish().divergences.dtype == np.float32


def test_extractor_matches_direct_computation():
    rng = np.random.default_rng(1)
    p = causal(rng, 20, 5)
    ex = TrackAExtractor(n_prompt=7, n_tokens=20)
    ex.add_layer(0, p)
    np.testing.assert_allclose(
        ex.finish().divergences, mtop_div_heads(p, 7).astype(np.float32), atol=1e-6
    )


def test_extractor_rejects_a_token_count_mismatch():
    rng = np.random.default_rng(2)
    ex = TrackAExtractor(n_prompt=3, n_tokens=10)
    with pytest.raises(ValueError, match="tokens"):
        ex.add_layer(0, causal(rng, 12, 2))


def test_extractor_rejects_a_duplicate_layer():
    rng = np.random.default_rng(3)
    ex = TrackAExtractor(n_prompt=3, n_tokens=10)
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


def test_intrinsic_dimension_recovers_a_plane_in_high_dimensions():
    """Points on a 2-d plane embedded in 50-d must estimate near 2, not near 50."""
    rng = np.random.default_rng(7)
    latent = rng.normal(size=(600, 2))
    basis = rng.normal(size=(2, 50))
    assert intrinsic_dimension_twonn(latent @ basis) == pytest.approx(2.0, abs=0.4)


def test_intrinsic_dimension_of_isotropic_noise_is_large():
    rng = np.random.default_rng(8)
    assert intrinsic_dimension_twonn(rng.normal(size=(600, 10))) > 6.0


def test_barcode_summary_is_fixed_width_and_named():
    rng = np.random.default_rng(9)
    dgms = vietoris_rips_diagrams(rng.normal(size=(60, 4)), maxdim=1)
    s = summarise_diagrams(dgms)
    assert len(s.values) == len(s.names) == 22  # 11 features per homology dimension
    assert np.all(np.isfinite(s.values))
    assert s.names[0] == "h0_count"
    assert set(s.as_dict()) == set(s.names)


def test_barcode_summary_rejects_an_unknown_scheme():
    with pytest.raises(ValueError, match="unknown scheme"):
        summarise_diagrams([np.zeros((0, 2))], scheme="fay-41d")


def test_subsample_stability_is_stable_on_a_clean_circle():
    rng = np.random.default_rng(10)
    theta = rng.uniform(0, 2 * np.pi, 300)
    circle = np.c_[np.cos(theta), np.sin(theta)]
    report = subsample_stability(
        circle, lambda d: summarise_diagrams(d).values, threshold=0.25, maxdim=1, seed=1
    )
    assert report.stable, str(report)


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
