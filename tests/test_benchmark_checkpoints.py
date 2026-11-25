from collections import Counter

import numpy as np
import pytest

from topodeception.experiments.ordering import generation_jobs, stratified_order
from topodeception.extraction.store import ShardWriter, read_manifest, read_shard


def test_prefixes_follow_population_and_shuffle_within_strata():
    rows = [
        (group, i)
        for group, n in [("large", 600), ("medium", 300), ("small", 100)]
        for i in range(n)
    ]
    ordered = stratified_order(rows, lambda r: r[0], 42)
    assert ordered == stratified_order(rows, lambda r: r[0], 42)
    assert ordered != stratified_order(rows, lambda r: r[0], 43)
    for n in (20, 100, 250, 500, 1000):
        counts = Counter(r[0] for r in ordered[:n])
        for group, fraction in [("large", 0.6), ("medium", 0.3), ("small", 0.1)]:
            assert abs(counts[group] - n * fraction) <= 2
    assert [i for g, i in ordered if g == "large"] != list(range(600))


def test_generation_visits_every_task_before_repeating():
    tasks = [dict(id=str(i), family=str(i % 3), true=bool(i % 2)) for i in range(30)]
    plan = dict(
        tasks=tasks,
        partitions={
            "train": [str(i) for i in range(20)],
            "held_out": [str(i) for i in range(20, 30)],
        },
        config={"seed": 42, "samples": 4},
    )
    jobs = generation_jobs(plan)
    assert len(jobs) == 120
    for start in range(0, 120, 30):
        assert len({t["id"] for t, s in jobs[start : start + 30]}) == 30
    assert all(t["id"] in plan["partitions"]["train"] for t, s in generation_jobs(plan, 40))


def test_shards_resume_only_durable_records_and_verify_hashes(tmp_path):
    meta = dict(model="m", revision="r", tokenizer="t", dtype="float32")
    writer = ShardWriter(tmp_path, "features", meta, shard_size=2)
    for i in range(3):
        writer.add(str(i), x=np.array([i]))
    assert read_manifest(tmp_path, "features")["status"] == "running"
    assert [r["record_id"] for r in read_shard(tmp_path, "features")] == ["0", "1"]
    resumed = ShardWriter(tmp_path, "features", meta, shard_size=2, resume=True)
    resumed.add("2", x=np.array([2]))
    resumed.close()
    assert read_manifest(tmp_path, "features")["status"] == "complete"
    assert [r["record_id"] for r in read_shard(tmp_path, "features")] == ["0", "1", "2"]
    with pytest.raises(ValueError, match="metadata changed"):
        ShardWriter(tmp_path, "features", meta | {"revision": "other"}, resume=True)
    manifest = read_manifest(tmp_path, "features")
    (tmp_path / "features" / manifest["shards"][0]["path"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="corrupt"):
        ShardWriter(tmp_path, "features", meta, resume=True)
