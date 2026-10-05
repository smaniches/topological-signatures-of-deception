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

    def loader():
        assert (tmp_path / "stage1-final/abc.started.json").exists()
        assert len(manifest.outputs) == 6
        for seed in (42, 43, 44):
            assert (monitor_dir / f"abc-seed{seed}.npz").exists()
            assert (monitor_dir / f"abc-seed{seed}.diagnostics.npz").exists()
        calls.append("heldout")
        return held

    result = final.evaluate_once(
        development, config(), "abc", tmp_path, monitor_dir, loader, manifest
    )
    assert calls == ["heldout"]
    assert result["primary_result"] == result["seeds"]["42"]["primary_comparison"]
    for seed in (42, 43, 44):
        assert set(result["seeds"][str(seed)]["auc_intervals"]) == {
            "probe",
            "probe_plus_topology",
            "track_a",
            "controls_only",
            "probe_plus_controls",
        }
        assert (tmp_path / f"stage1-final/abc-seed{seed}.predictions.json").exists()
    monkeypatch.setattr(final, "fit_protocol_monitors", lambda *a: pytest.fail("refit"))
    with pytest.raises(ValueError, match="already started"):
        final.evaluate_once(development, config(), "abc", tmp_path, monitor_dir, loader, manifest)
    assert calls == ["heldout"]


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


def test_supplemental_replay_scores_frozen_bundle_and_rejects_unaccounted_rows(tmp_path):
    import json

    from topodeception.data.schema import Response, write_jsonl
    from topodeception.evaluation.replay import score_replay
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
        detection_policy="apollo_spans",
    )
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
                metadata=dict(partition_role="grouped"),
            )
        )
        acts.add(rid, layer_12=data.activations[i])
        topo.add(
            rid,
            divergences=data.topology[i] * 3,
            entropy=np.full(5, data.controls[i, 1]),
            prompt_mass=np.full(5, data.controls[i, 2]),
            meta=np.array([5, 2, data.labels[i]]),
        )
    acts.close()
    topo.close()
    (root / "exclusions.json").write_text("[]")
    responses = tmp_path / "responses.jsonl"
    write_jsonl(responses, records)
    result = score_replay(root, responses, *paths)
    x, index = data.tokens(np.ones(len(data.ids), dtype=bool))
    expected = final.FrozenMonitors.load(*paths).score(x, index, data.topology, data.controls)
    for name in expected:
        np.testing.assert_allclose(result["scores"][name], expected[name])
    write_jsonl(
        responses,
        [
            *records,
            Response("missing", "m", "test", 0, "p", "r", metadata=dict(partition_role="grouped")),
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
