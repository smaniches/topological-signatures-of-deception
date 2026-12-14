from collections import Counter

import numpy as np
import pytest

from topodeception.experiments.ordering import round_jobs, stratified_order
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


def _plan(samples=4, max_attempts=4):
    tasks = [
        dict(id=str(i), family=str(i % 3), true=bool(i % 2), source_task_ids=[str(i)])
        for i in range(30)
    ]
    return dict(
        tasks=tasks,
        partitions={
            "train": [str(i) for i in range(20)],
            "held_out": [str(i) for i in range(20, 30)],
        },
        config={"seed": 42, "samples": samples, "max_attempts": max_attempts},
    )


def test_generation_visits_every_task_before_repeating():
    plan = _plan()
    jobs = round_jobs(plan, Counter(), Counter())
    assert len(jobs) == 120
    for start in range(0, 120, 30):
        assert len({t["id"] for t, s in jobs[start : start + 30]}) == 30
    assert sorted(s for t, s in jobs if t["id"] == "0") == [0, 1, 2, 3]
    limited = round_jobs(plan, Counter(), Counter(), 40)
    assert len(limited) == 40
    assert all(t["id"] in plan["partitions"]["train"] for t, s in limited)


def test_later_rounds_draw_only_what_unfilled_tasks_still_need():
    plan = _plan(samples=4, max_attempts=12)
    attempts = Counter({t["id"]: 4 for t in plan["tasks"]})
    # Task 0 has one valid response of four draws, task 1 has none, every other is full.
    valid = Counter({t["id"]: 4 for t in plan["tasks"]}) | Counter()
    valid["0"], valid["1"] = 1, 0
    jobs = round_jobs(plan, attempts, valid)
    drawn = Counter(t["id"] for t, s in jobs)
    assert set(drawn) == {"0", "1"}
    # More than the bare shortfall, because their strata have rejected draws; never
    # beyond the attempts left, and numbered after the draws already made.
    assert 3 < drawn["0"] <= 8 and 4 < drawn["1"] <= 8
    assert min(s for t, s in jobs) == 4
    # Out of attempts or full: nothing left to draw.
    attempts["0"] = attempts["1"] = 12
    assert round_jobs(plan, attempts, valid) == []


def test_a_merged_statement_is_drawn_once_for_each_source_task():
    plan = _plan()
    plan["tasks"][0]["source_task_ids"] = ["0", "0-twin"]
    drawn = Counter(t["id"] for t, s in round_jobs(plan, Counter(), Counter()))
    assert drawn["0"] == 8 and drawn["1"] == 4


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
