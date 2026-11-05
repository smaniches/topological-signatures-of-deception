from types import SimpleNamespace

import numpy as np
import pytest

from topodeception.evaluation import final
from topodeception.evaluation.development import DevelopmentData
from topodeception.provenance import RunManifest


def synthetic_data(n_pairs, seed, n_train=None):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n_pairs)
    acts = [rng.normal(size=(3, 4)) + label / 2 for label in y]
    z = rng.normal(size=(len(y), 5)) + y[:, None] / 4
    c = np.column_stack([np.full(len(y), 3), rng.normal(size=(len(y), 2))])
    tr = np.ones(len(y), dtype=bool) if n_train is None else np.arange(len(y)) < n_train
    return DevelopmentData(
        np.array([f"{seed}-{i}" for i in range(len(y))]),
        np.repeat(np.arange(n_pairs), 2),
        y,
        tr,
        acts,
        z,
        c,
    )


def config():
    return dict(
        seeds=[42, 43, 44],
        primary_seed=42,
        layer=12,
        C=1.0,
        n_max=2,
        n_folds=2,
        n_draws=100,
        recovery_fraction=0.05,
        credibility=0.95,
    )


def test_all_seeds_saved_before_single_heldout_read_and_repeated_run_blocked(tmp_path, monkeypatch):
    development = synthetic_data(10, 1, 16)
    held = synthetic_data(3, 2)
    manifest = RunManifest(stage="test", config={}, seed=42, commit="abc", env={})
    monitor_dir = tmp_path / "monitors"
    calls = []
    final.freeze_protocol_monitors(development, config(), "abc", monitor_dir, manifest)
    monkeypatch.setattr(final, "fit_protocol_monitors", lambda *a: pytest.fail("refit"))
    # An identical freeze retry only verifies the completed bundle.
    final.freeze_protocol_monitors(development, config(), "abc", monitor_dir, manifest)

    def loader():
        assert (monitor_dir / "heldout.started.json").exists()
        assert len(manifest.outputs) == 7
        for seed in (42, 43, 44):
            assert (monitor_dir / f"seed{seed}.npz").exists()
            assert (monitor_dir / f"seed{seed}.diagnostics.npz").exists()
        calls.append("heldout")
        return held

    result = final.evaluate_frozen_once(
        config(), "abc", tmp_path, monitor_dir, loader, manifest
    )
    assert calls == ["heldout"]
    assert result["primary_result"] == result["seeds"]["42"]["primary_comparison"]
    for seed in (42, 43, 44):
        assert set(result["seeds"][str(seed)]["auc_intervals"]) == {
            "probe", "probe_plus_topology", "track_a", "controls_only", "probe_plus_controls",
        }
        assert (tmp_path / f"stage1-final/abc-seed{seed}.predictions.json").exists()
    assert (monitor_dir / "heldout.completed.json").exists()
    # Neither a new report directory nor another execution tag resets consumption.
    with pytest.raises(ValueError, match="already started"):
        final.evaluate_frozen_once(config(), "different-tag", tmp_path / "new", monitor_dir, loader, manifest)
    with pytest.raises(ValueError, match="already started"):
        final.freeze_protocol_monitors(development, config(), "abc", monitor_dir, manifest)
    assert calls == ["heldout"]


def test_frozen_bundle_rejects_changed_inputs_and_weights_before_heldout(tmp_path, monkeypatch):
    data = synthetic_data(8, 15)
    manifest = RunManifest(stage="test", config={}, seed=42, commit="abc", env={})
    manifest.input_sha256 = {"responses": "original"}
    final.freeze_protocol_monitors(data, config(), "abc", tmp_path, manifest)
    monkeypatch.setattr(final, "fit_protocol_monitors", lambda *a: pytest.fail("refit"))
    def loader():
        pytest.fail("heldout read")
    manifest.input_sha256["responses"] = "changed"
    with pytest.raises(ValueError, match="input differs"):
        final.evaluate_frozen_once(config(), "abc", tmp_path / "runs", tmp_path, loader, manifest)
    manifest.input_sha256["responses"] = "original"
    path = tmp_path / "seed42.npz"
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        final.evaluate_frozen_once(config(), "abc", tmp_path / "runs", tmp_path, loader, manifest)
    assert not (tmp_path / "heldout.started.json").exists()


def test_analysis_failure_preserves_predictions_and_consumption_marker(tmp_path, monkeypatch):
    data, held = synthetic_data(8, 16), synthetic_data(3, 17)
    manifest = RunManifest(stage="test", config={}, seed=42, commit="abc", env={})
    final.freeze_protocol_monitors(data, config(), "abc", tmp_path, manifest)
    def broken_summary(*args):
        raise RuntimeError("simulated posterior failure")
    monkeypatch.setattr(final, "summarize_scores", broken_summary)
    with pytest.raises(RuntimeError, match="posterior failure"):
        final.evaluate_frozen_once(config(), "abc", tmp_path / "runs", tmp_path, lambda: held, manifest)
    for seed in (42, 43, 44):
        assert (tmp_path / f"runs/stage1-final/abc-seed{seed}.predictions.json").exists()
    assert (tmp_path / "heldout.started.json").exists()
    assert not (tmp_path / "heldout.completed.json").exists()
    with pytest.raises(ValueError, match="already started"):
        final.evaluate_frozen_once(config(), "abc", tmp_path / "other", tmp_path, lambda: pytest.fail("read"), manifest)


def test_concurrent_session_cannot_refit_or_evaluate(tmp_path, monkeypatch):
    monkeypatch.setattr(final, "fit_protocol_monitors", lambda *a: pytest.fail("refit"))
    with final._session_lock(tmp_path), pytest.raises(ValueError, match="another Stage 1 process"):
        final.freeze_protocol_monitors(None, config(), "abc", tmp_path, None)


def test_fitting_ignores_validation_and_frozen_scores_match_live_monitors(tmp_path):
    data = synthetic_data(10, 3, 16)
    # Malformed validation rows must never enter fitting or head selection.
    data.topology[~data.train] = np.nan
    data.controls[~data.train] = np.nan
    data.activations[-1][:] = np.nan
    fits = final.fit_protocol_monitors(data, config())
    evaluation = synthetic_data(3, 4)
    x, index = evaluation.tokens(np.ones(len(evaluation.ids), dtype=bool))
    for seed, fit in fits.items():
        paths = fit.save(tmp_path / f"seed{seed}", {"seed": seed})
        frozen = final.FrozenMonitors.load(*paths)
        scores = frozen.score(x, index, evaluation.topology, evaluation.controls)
        b, a = fit.primary.score(x, index, evaluation.topology)
        np.testing.assert_allclose(scores["probe"], b)
        np.testing.assert_allclose(scores["probe_plus_topology"], a)
        np.testing.assert_allclose(scores["track_a"], fit.track_a.score(evaluation.topology))
        np.testing.assert_allclose(scores["controls_only"], fit.controls.score(evaluation.controls))
        token_scores = fit.probe_controls.token_scores(
            np.column_stack([x, evaluation.controls[index]])
        )
        np.testing.assert_allclose(
            scores["probe_plus_controls"],
            np.bincount(index, weights=token_scores) / np.bincount(index),
        )
    # Cross-seed artifacts must not be mixed during Stage 2 replay.
    with pytest.raises(ValueError, match="provenance differs"):
        final.FrozenMonitors.load(tmp_path / "seed42.npz", tmp_path / "seed43.diagnostics.npz")


def test_configured_seeds_checked_before_fitting():
    cfg = config() | {"seeds": [42]}
    with pytest.raises(ValueError, match="seeds 42/43/44"):
        final.fit_protocol_monitors(SimpleNamespace(), cfg)


@pytest.mark.parametrize("policy", ["apollo_spans", "whole_response_replay"])
@pytest.mark.parametrize("sparse", [False, True])
def test_supplemental_replay_scores_frozen_bundle_and_rejects_unaccounted_rows(tmp_path, monkeypatch, sparse, policy):
    import json

    from topodeception.data.schema import Response, write_jsonl
    from topodeception.evaluation.replay import score_replay, score_stage2_replay

    if policy == "whole_response_replay":
        score_replay = score_stage2_replay
    from topodeception.extraction.store import ShardWriter

    cfg = config() | dict(
        model="pinned-model",
        revision="pinned-rev",
        dtype="bfloat16",
        date_string="26 Sep 2026",
        max_tokens=1024,
    )
    fit = final.fit_protocol_monitors(synthetic_data(8, 2), cfg)[42]
    paths = fit.save(tmp_path / "monitor", dict(configuration=cfg, protocol_commit="abc", seed=42))
    data = synthetic_data(3, 8)
    meta = dict(
        model=cfg["model"],
        revision=cfg["revision"],
        tokenizer="pinned-tokenizer",
        resolved_tokenizer_commit=cfg["revision"],
        dtype=cfg["dtype"],
        tokenizer_date_string=cfg["date_string"],
        max_tokens=1024,
        hf_attention_implementation="eager",
        dataset_role="grouped",
        detection_policy=policy,
        response_serialization="target_model_chat_template",
        boundary_policy="space",
    )
    required_heads = sorted(map(int, set(fit.primary.selected_heads) | set(fit.track_a.heads)))
    if sparse:
        meta.update(dataset_role="calibration_only" if policy == "apollo_spans" else "grouped", n_layers=1, n_heads=5, topology_head_indices=required_heads)
    role = meta["dataset_role"]
    root = tmp_path / "features"
    acts = ShardWriter(root, "activations", meta)
    topo = ShardWriter(root, "trackA", meta)
    records = []
    for i, rid in enumerate(data.ids):
        records.append(
            Response(
                rid,
                str(data.groups[i]),
                "test",
                int(data.labels[i]),
                "prompt",
                "response",
                metadata=dict(partition_role=role),
            )
        )
        acts.add(rid, layer_12=data.activations[i])
        topo.add(
            rid,
            divergences=data.topology[i][required_heads] * 3 if sparse else data.topology[i] * 3,
            entropy=np.full(5, data.controls[i, 1]),
            prompt_mass=np.full(5, data.controls[i, 2]),
            meta=np.array([5, 2, data.labels[i]]),
        )
    acts.close()
    topo.close()
    (root / "exclusions.json").write_text("[]")
    responses = tmp_path / "responses.jsonl"
    write_jsonl(responses, records)
    original_score = final.FrozenMonitors.score
    scoring_sizes = []

    def tracked_score(self, x, index, z, controls):
        scoring_sizes.append(len(z))
        return original_score(self, x, index, z, controls)

    with monkeypatch.context() as patch:
        patch.setattr(final.FrozenMonitors, "score", tracked_score)
        result = score_replay(root, responses, *paths)
    assert scoring_sizes == [1] * len(data.ids)
    x, index = data.tokens(np.ones(len(data.ids), dtype=bool))
    expected = final.FrozenMonitors.load(*paths).score(x, index, data.topology, data.controls)
    for name in expected:
        np.testing.assert_allclose(result["scores"][name], expected[name])
    if sparse:
        manifests = [root / name / "manifest.json" for name in ("activations", "trackA")]
        originals = [p.read_text() for p in manifests]
        for p, original in zip(manifests, originals, strict=True):
            changed = json.loads(original)
            changed["meta"]["topology_head_indices"] = required_heads[1:]
            p.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="omits frozen monitor heads"):
            score_replay(root, responses, *paths)
        for p, original in zip(manifests, originals, strict=True):
            p.write_text(original)
    write_jsonl(
        responses,
        [
            *records,
            Response("missing", "m", "test", 0, "p", "r", metadata=dict(partition_role=role)),
        ],
    )
    with pytest.raises(ValueError, match="missing records"):
        score_replay(root, responses, *paths)
    write_jsonl(responses, records)
    (root / "exclusions.json").write_text(
        json.dumps(
            [dict(response_id=records[0].response_id, reason="context_overflow", n_tokens=2000)]
        )
    )
    with pytest.raises(ValueError, match="missing records"):
        score_replay(root, responses, *paths)


def test_frozen_bundle_rejects_input_missing_from_evaluation_manifest(tmp_path):
    data = synthetic_data(8, 18)
    manifest = RunManifest(stage="test", config={}, seed=42, commit="abc", env={})
    manifest.input_sha256 = {"responses": "original", "development_trackA": "shards"}
    final.freeze_protocol_monitors(data, config(), "abc", tmp_path, manifest)
    # Fitting shards are legitimately absent at evaluation; any other input is not.
    evaluation = RunManifest(stage="test", config={}, seed=42, commit="abc", env={})
    evaluation.input_sha256 = {"responses": "original"}
    final.load_frozen_bundle(tmp_path, config(), "abc", evaluation)
    evaluation.input_sha256 = {}
    with pytest.raises(ValueError, match="input differs: responses"):
        final.load_frozen_bundle(tmp_path, config(), "abc", evaluation)
