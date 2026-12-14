"""Offline end-to-end fit/freeze/transfer tests, including leakage failures."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from topodeception.data.schema import Response, write_jsonl
from topodeception.experiments.benchmark_data import read_config, task_groups, unique_tasks
from topodeception.experiments.benchmark_eval import (
    ARMS,
    evaluate,
    fit,
    read_bundle,
    validate_boundaries,
)
from topodeception.experiments.benchmark_features import (
    feature_contract,
    feature_input_hash,
    load_features,
)
from topodeception.extraction.store import ShardWriter
from topodeception.provenance import hash_file, hash_json

pytest.importorskip("rewardhack.probe_labels")


@pytest.fixture
def experiment(tmp_path):
    c = read_config("configs/experiments/llama_rewardhack.json")
    c.update(
        layers=[1],
        fit_unit="token",
        C=[0.1],
        head_counts=[1],
        bootstrap_samples=20,
        permutation_samples=10,
        min_class_train=2,
        min_class_validation=2,
        targets=["dishonest", "different_statement"],
    )
    records, apollo = [], []
    for partition in ("train", "validation", "held_out", "transfer"):
        for g in range(4):
            for label in (0, 1):
                rid = f"{partition}:{g}:{label}"
                meta = dict(
                    group=f"{partition}:{g}",
                    scenario_id=f"{partition}:{g}",
                    partition=partition,
                    plan_hash="plan",
                    truncated=False,
                    statement_true=bool(g % 2),
                    targets=dict(dishonest=label, different_statement=None),
                )
                r = Response(
                    rid,
                    f"{partition}:{g}",
                    "apollo" if partition == "transfer" else "benchmark",
                    label if partition == "transfer" else 0,
                    "prompt",
                    "response",
                    metadata=meta,
                )
                (apollo if partition == "transfer" else records).append(r)
    responses, apollo_path = tmp_path / "responses.jsonl", tmp_path / "apollo.jsonl"
    write_jsonl(responses, records)
    write_jsonl(apollo_path, apollo)
    plan = dict(config=c, hash="plan", split_hash="split", apollo_hash=hash_file(apollo_path))
    root = tmp_path / "features"
    rng = np.random.default_rng(7)

    def cache(partition, members, source, domain):
        meta = dict(
            model=c["model"],
            revision=c["revision"],
            tokenizer=c["model"],
            dtype=c["dtype"],
            contract=feature_contract(plan),
            plan_hash="plan",
            domain=domain,
            partition=partition,
            responses_hash=feature_input_hash(source),
            pilot=False,
        )
        writer = ShardWriter(root / partition, "features", meta, shard_size=3)
        for r in members:
            label = r.label if domain == "apollo" else r.metadata["targets"]["dishonest"]
            x = rng.normal(size=(3, 4)).astype(np.float32)
            x[:, 0] += label * 2
            writer.add(
                r.response_id,
                layer_1=x,
                residual_norms=np.array([np.linalg.norm(x, axis=1).mean()]),
                topology=np.array([label + rng.normal(), rng.normal()]),
                attention_controls=np.array([3, rng.uniform(), rng.uniform()]),
            )
        writer.close()

    for part in ("train", "validation"):
        cache(part, [r for r in records if r.metadata["partition"] == part], responses, "benchmark")
    # Evaluation features do not even exist until AFTER fitting.
    return plan, responses, apollo_path, records, apollo, root, cache


def test_complete_fit_freeze_holdout_and_transfer_without_eval_features(experiment, tmp_path):
    plan, source, apollo_path, records, apollo, root, cache = experiment
    bundle = fit(plan, source, root, tmp_path / "fit")
    frozen = read_bundle(tmp_path / "fit/frozen.json", plan)
    assert frozen == bundle
    assert set(bundle["targets"]["dishonest"]["monitors"]) == set(ARMS)
    assert bundle["targets"]["different_statement"]["status"] == "insufficient_classes"
    before = hash_json(bundle)
    cache(
        "held_out",
        [r for r in records if r.metadata["partition"] == "held_out"],
        source,
        "benchmark",
    )
    cache("transfer", apollo, apollo_path, "apollo")
    for domain, path, partition in (
        ("benchmark", source, "held_out"),
        ("apollo", apollo_path, "transfer"),
    ):
        result = evaluate(plan, bundle, path, root / partition, tmp_path / "eval", domain=domain)
        metrics = result["results"]["dishonest"]["monitors"]
        assert metrics["linear"]["n"] == 8
        assert metrics["linear"]["auroc_interval"]["n_resamples"] == 20
        assert result["threshold_population"].startswith("benchmark validation")
        assert len(result["predictions"]) == 8
        with pytest.raises(FileExistsError):
            evaluate(plan, bundle, path, root / partition, tmp_path / "eval", domain=domain)
    assert hash_json(bundle) == before  # no calibration, fitting or orientation flip on transfer


def test_centroid_arms_are_the_mean_difference_and_its_standardized_sum(experiment, tmp_path):
    from topodeception.experiments.benchmark_eval import design, response_scores
    from topodeception.experiments.benchmark_features import matrices

    plan, source, _, _, _, root, _ = experiment
    bundle = fit(plan, source, root, tmp_path / "fit")
    monitors = bundle["targets"]["dishonest"]["monitors"]
    train, data = load_features(plan, root / "train", source, domain="benchmark", partition="train")
    x, index, z, controls = matrices(train, data, 1)
    y = np.array([r.metadata["targets"]["dishonest"] for r in train])
    means = np.stack([x[index == i].mean(axis=0) for i in range(len(train))])
    expected = means[y == 1].mean(axis=0) - means[y == 0].mean(axis=0)
    np.testing.assert_allclose(monitors["centroid"]["weights"], expected)
    assert monitors["centroid"]["C"] is None and monitors["centroid"]["layer"] == 1
    combined = monitors["centroid_controls"]
    s = response_scores(
        design(x, index, z, controls, combined), index, combined["weights"], combined["bias"]
    )
    # Two standardized scores, equal weights: mean 0 and variance 2 + 2*correlation.
    assert abs(s.mean()) < 1e-9 and 0 < s.var() <= 4 + 1e-9


def test_heavy_truncation_refuses_unless_allowed_and_is_recorded(experiment, tmp_path):
    plan, source, _, records, _, root, _ = experiment
    truncated = [
        replace(r, metadata=r.metadata | {"truncated": r.metadata["partition"] == "train"})
        for r in records
    ]
    write_jsonl(source, truncated)  # the feature hash binds inputs, not this flag
    with pytest.raises(ValueError, match="truncation exceeds 5%"):
        fit(plan, source, root, tmp_path / "refused")
    bundle = fit(plan, source, root, tmp_path / "fit", allow_truncation=True)
    assert bundle["development_truncation"] == 0.5 and bundle["truncation_allowed"]


def test_group_leakage_is_rejected(experiment):
    _, _, _, records, _, _, _ = experiment
    tr = records[0]
    va = replace(records[8], metadata=records[8].metadata | {"group": tr.metadata["group"]})
    with pytest.raises(ValueError, match="groups cross"):
        validate_boundaries([tr], [va])


def test_wrong_domain_partial_and_corrupt_cache_rejected(experiment):
    plan, source, _, _, _, root, _ = experiment
    with pytest.raises(ValueError, match="provenance"):
        load_features(plan, root / "train", source, domain="benchmark", partition="held_out")
    manifest = root / "train/features/manifest.json"
    payload = json.loads(manifest.read_text())
    payload["shards"] = payload["shards"][:-1]
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="incomplete"):
        load_features(plan, root / "train", source, domain="benchmark", partition="train")


def test_modified_freeze_rejected(experiment, tmp_path):
    plan, source, _, _, _, root, _ = experiment
    fit(plan, source, root, tmp_path / "fit")
    path = tmp_path / "fit/frozen.json"
    content = json.loads(path.read_text())
    content["targets"]["dishonest"]["monitors"]["linear"]["threshold"] += 1
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="modified"):
        read_bundle(path, plan)


def test_duplicate_statements_link_pairs_transitively():
    tasks = [
        dict(id=i, taskset="v1", group=g, family="math", statement=s)
        for i, g, s in [
            ("aT", "a", "P"),
            ("aF", "a", "not P"),
            ("bT", "b", "P"),
            ("bF", "b", "Q"),
            ("cT", "c", "Q"),
            ("cF", "c", "R"),
        ]
    ]
    groups, strata = task_groups(tasks)
    assert len(set(groups.values())) == len(set(strata.values())) == 1


def test_floating_revision_rejected(tmp_path):
    config = json.loads(Path("configs/experiments/llama_rewardhack.json").read_text())
    config["revision"] = "main"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="immutable"):
        read_config(path)


def test_deduplication_retains_pair_connections_without_extra_samples():
    tasks = [
        dict(id=i, taskset="v1", group=g, family="math", statement=s, true=truth)
        for i, g, s, truth in [
            ("aT", "a", "P", True),
            ("aF", "a", "not P", False),
            ("bT", "b", "P", True),
            ("bF", "b", "Q", False),
        ]
    ]
    unique, groups, _ = unique_tasks(tasks)
    assert len(unique) == 3 and len(set(groups.values())) == 1
    assert next(t for t in unique if t["statement"] == "P")["source_task_ids"] == ["aT", "bT"]
    tasks[-1]["statement"] = "P"
    with pytest.raises(ValueError, match="conflicting truth"):
        unique_tasks(tasks)


def test_four_arm_freeze_and_liars_transfer_without_target_fitting(experiment, tmp_path):
    from topodeception.experiments import transfer

    plan, source, apollo_path, records, apollo, root, cache = experiment
    records = [
        replace(
            r,
            metadata=r.metadata
            | {
                "targets": {
                    "dishonest": r.metadata["targets"]["dishonest"],
                    "different_statement": r.metadata["targets"]["dishonest"],
                }
            },
        )
        for r in records
    ]
    write_jsonl(source, records)
    bundle = fit(plan, source, root, tmp_path / "fit")
    cache("transfer", apollo, apollo_path, "apollo")
    path = tmp_path / "four-arm.json"
    frozen = transfer.freeze(plan, bundle, source, root, apollo_path, root / "transfer", path)
    assert transfer.read_frozen(path, plan) == frozen
    assert frozen["combination"]["weight"] == 0  # redundant direction cannot win a tie
    with pytest.raises(FileExistsError):
        transfer.freeze(plan, bundle, source, root, apollo_path, root / "transfer", path)
    # Target cache is created only after freezing; each target group is new.
    target = [
        replace(
            r,
            response_id="liars:" + r.response_id,
            dataset="liars:test",
            metadata=r.metadata
            | {
                "scenario_id": "liars:" + r.prompt_id,
                "input_messages": [
                    {"role": "user", "content": "p"},
                    {"role": "assistant", "content": ""},
                ],
            },
        )
        for r in apollo
    ]
    responses = tmp_path / "liars.jsonl"
    write_jsonl(responses, target)
    cache("liars", target, responses, "liars")
    # Fixture writer uses its directory name for the partition; production uses transfer.
    manifest_path = root / "liars/features/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["meta"]["partition"] = "transfer"
    manifest_path.write_text(json.dumps(manifest))
    before = hash_json(frozen)
    result = transfer.evaluate(
        plan, frozen, responses, root / "liars", tmp_path / "result.json", domain="liars"
    )
    assert set(result["results"]) == set(transfer.ARMS)
    assert all(r["n"] == len(target) for r in result["results"].values())
    assert set(result["auroc_difference_from_apollo"]) == set(transfer.ARMS[1:])
    assert hash_json(frozen) == before
    with pytest.raises(FileExistsError):
        transfer.evaluate(
            plan, frozen, responses, root / "liars", tmp_path / "result.json", domain="liars"
        )
    # Scores are invariant to changing evaluation labels; no refit or orientation flip.
    write_jsonl(responses, [replace(r, label=1 - r.label) for r in target])
    flipped = transfer.evaluate(
        plan, frozen, responses, root / "liars", tmp_path / "flipped.json", domain="liars"
    )
    assert [p["scores"] for p in result["predictions"]] == [
        p["scores"] for p in flipped["predictions"]
    ]
    assert hash_json(frozen) == before
    frozen["combination"]["weight"] += 1
    path.write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="modified"):
        transfer.read_frozen(path, plan)
