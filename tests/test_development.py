import numpy as np
import pytest

from topodeception.data.schema import Response
from topodeception.evaluation import development as dev
from topodeception.splits import Split


@pytest.fixture
def extraction(monkeypatch):
    records = [
        Response(f"{p}-{y}", p, "test", y, "prompt", "response")
        for p in ("train", "validation", "held")
        for y in (0, 1)
    ]
    split = Split(("train",), ("validation",), ("held",), (0.6, 0.2, 0.2), 42)
    meta = dict(
        model="meta-llama/Llama-3.1-8B-Instruct",
        revision="0e9e39f249a16976918f6564b8830bc894c89659",
        resolved_tokenizer_commit="0e9e39f249a16976918f6564b8830bc894c89659",
        dtype="bfloat16",
        boundary_policy="space",
        hf_attention_implementation="eager",
        response_serialization="target_model_chat_template",
        tokenizer_date_string="26 Sep 2026",
        max_tokens=1024,
    )
    streams = {}
    for name in ("activations", "trackA"):
        streams[name] = [
            dict(
                record_id=r.response_id,
                layer_12=np.ones((2, 3)),
                meta=np.array([4, 2, r.label]),
                divergences=np.ones((2, 2)),
                entropy=np.ones(2),
                prompt_mass=np.ones(2),
            )
            for r in records
            if r.prompt_id != "held"
        ]
    monkeypatch.setattr(dev, "load_jsonl", lambda path: iter(records))
    monkeypatch.setattr(dev, "read_manifest", lambda root, name: {"meta": meta})
    monkeypatch.setattr(dev, "read_shard", lambda root, name: iter(streams[name]))
    return records, split, meta, streams


def test_development_rejects_held_out_features(extraction, tmp_path):
    records, split, _, streams = extraction
    row = dict(streams["activations"][0], record_id=records[-1].response_id)
    streams["activations"].append(row)
    with pytest.raises(ValueError, match="held-out"):
        dev.load_development(tmp_path, tmp_path / "responses", split)


def test_heldout_loader_rejects_development_records(extraction, tmp_path):
    _, split, _, _ = extraction
    with pytest.raises(ValueError, match="development features"):
        dev.load_heldout(tmp_path, tmp_path / "responses", split)


def test_development_requires_agreed_policy_and_complete_pairs(extraction, tmp_path):
    _, split, meta, streams = extraction
    data = dev.load_development(tmp_path, tmp_path / "responses", split)
    assert len(data.ids) == 4
    meta["boundary_policy"] = "separate"
    with pytest.raises(ValueError, match="provenance"):
        dev.load_development(tmp_path, tmp_path / "responses", split)
    meta["boundary_policy"] = "space"
    for stream in streams.values():
        stream.pop()
    with pytest.raises(ValueError, match="incomplete"):
        dev.load_development(tmp_path, tmp_path / "responses", split)
    with pytest.raises(ValueError, match="one honest"):
        dev.load_development(tmp_path, tmp_path / "responses", split, allow_partial=True)


def test_permutation_preserves_matched_classes():
    labels = np.tile([0, 1], 25)
    groups = np.repeat(np.arange(25), 2)
    swapped = dev.swap_pair_labels(labels, groups, np.random.default_rng(42))
    np.testing.assert_array_equal(swapped.reshape(-1, 2).sum(axis=1), 1)
    assert np.any(labels != swapped)


def test_heldout_requires_frozen_template_date_and_context_limit(extraction, tmp_path):
    records, split, meta, streams = extraction
    for stream in streams.values():
        template = stream[0]
        stream[:] = [
            dict(template, record_id=r.response_id, meta=np.array([4, 2, r.label]))
            for r in records
            if r.prompt_id == "held"
        ]
    assert len(dev.load_heldout(tmp_path, tmp_path / "responses", split).ids) == 2
    meta["tokenizer_date_string"] = "5 Oct 2026"
    with pytest.raises(ValueError, match="provenance"):
        dev.load_heldout(tmp_path, tmp_path / "responses", split)
    meta["tokenizer_date_string"] = "26 Sep 2026"
    meta["max_tokens"] = 2048
    with pytest.raises(ValueError, match="provenance"):
        dev.load_heldout(tmp_path, tmp_path / "responses", split)


def test_revision_validation_uses_selected_config(extraction, tmp_path):
    from topodeception.configuration import load_config

    _, split, meta, _ = extraction
    cfg = load_config("configs/stage/stage1_review.json") | {"revision": "a" * 40}
    with pytest.raises(ValueError, match="provenance"):
        dev.load_development(tmp_path, tmp_path / "responses", split, config=cfg)
    meta["revision"] = meta["resolved_tokenizer_commit"] = cfg["revision"]
    assert len(dev.load_development(tmp_path, tmp_path / "responses", split, config=cfg).ids) == 4


@pytest.mark.parametrize("missing_prompt", ["train", "validation"])
def test_development_rejects_source_and_shards_missing_same_pair(
    extraction, tmp_path, missing_prompt
):
    records, split, _, streams = extraction
    missing_ids = {r.response_id for r in records if r.prompt_id == missing_prompt}
    records[:] = [r for r in records if r.response_id not in missing_ids]
    for stream in streams.values():
        stream[:] = [row for row in stream if row["record_id"] not in missing_ids]
    with pytest.raises(ValueError, match="source is missing development prompts"):
        dev.load_development(tmp_path, tmp_path / "responses", split)


def test_heldout_rejects_source_and_shards_missing_same_pair(extraction, tmp_path):
    records, split, _, streams = extraction
    records[:] = [r for r in records if r.prompt_id != "held"]
    for stream in streams.values():
        stream.clear()
    with pytest.raises(ValueError, match="source is missing heldout prompts"):
        dev.load_heldout(tmp_path, tmp_path / "responses", split)
