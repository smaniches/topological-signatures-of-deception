"""Real CLI, Git tags, disk shards and fitting on synthetic data; no mocks/network."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from topodeception.data.schema import Response, write_jsonl
from topodeception.extraction.store import ShardWriter
from topodeception.provenance import sha256_file
from topodeception.splits import Split


@pytest.fixture
def frozen_cli(tmp_path):
    source = Path(__file__).resolve().parents[1]
    repo = tmp_path / "repo"
    shutil.copytree(source / "src", repo / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "scripts").mkdir()
    shutil.copyfile(source / "scripts/04_stage1_eval.py", repo / "scripts/04_stage1_eval.py")
    (repo / ".gitignore").write_text("__pycache__/\n")
    split = Split(tuple(f"t{i}" for i in range(8)), ("v0", "v1"), ("h0", "h1"), (0.6, 0.2, 0.2), 42)
    split_path = repo / "split.json"
    split.to_json(split_path)
    records = [Response(f"{p}-{y}", p, "synthetic", y, "prompt", "answer")
               for p in (*split.train, *split.validation, *split.held_out) for y in (0, 1)]
    responses = tmp_path / "responses.jsonl"
    write_jsonl(responses, records)
    cfg = dict(status="frozen", model="synthetic", revision="a" * 40, dtype="float32",
        boundary_policy="space", date_string="26 Sep 2026", max_tokens=16, layer=0,
        C=1., n_max=2, n_folds=2, seeds=[42, 43, 44], primary_seed=42,
        n_draws=100, recovery_fraction=.05, credibility=.95, split_hash=split.hash,
        stage2_config="stage2.json", calibration_config="calibration.json")
    config = repo / "stage1.json"
    config.write_text(json.dumps(cfg))
    for name in ("stage2", "calibration"):
        (repo / f"{name}.json").write_text(json.dumps(dict(status="frozen")))
    meta = dict(model=cfg["model"], revision=cfg["revision"], tokenizer="synthetic",
        resolved_tokenizer_commit=cfg["revision"], dtype="float32", boundary_policy="space",
        hf_attention_implementation="eager", response_serialization="target_model_chat_template",
        tokenizer_date_string=cfg["date_string"], max_tokens=16)
    rng = np.random.default_rng(19)
    for partition in ("development", "heldout"):
        root = tmp_path / partition
        acts = ShardWriter(root, "activations", meta, shard_size=3)
        topo = ShardWriter(root, "trackA", meta, shard_size=3)
        for i, record in enumerate(records):
            if (record.prompt_id in split.held_out) != (partition == "heldout"):
                continue
            length = 2 + i % 3
            acts.add(record.response_id, layer_0=rng.normal(size=(length, 4)))
            topo.add(record.response_id, divergences=rng.random(4), entropy=rng.random(4),
                prompt_mass=rng.random(4), meta=np.array([2 + length, 2, record.label]))
        acts.close()
        topo.close()
    state = tmp_path / "state"
    execution = repo / "execution.json"
    execution.write_text(json.dumps(dict(status="frozen", state_dir=str(state),
        analysis_config="stage1.json", analysis_sha256=sha256_file(config),
        development_manifests_sha256={name: sha256_file(tmp_path / "development" / name / "manifest.json")
                                     for name in ("activations", "trackA")})))
    for args in (("init", "-q"), ("add", "."),
                 ("-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "fixture"),
                 ("tag", "synthetic-execution")):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    def run(phase, *, runs="runs"):
        partition = "development" if phase == "freeze" else "heldout"
        command = [sys.executable, "scripts/04_stage1_eval.py", "--phase", phase,
            "--" + ("development" if phase == "freeze" else "heldout") + "-activations", str(tmp_path / partition),
            "--responses", str(responses), "--split", str(split_path), "--config", str(config),
            "--execution-config", str(execution), "--protocol-tag", "synthetic-execution",
            "--runs-dir", str(tmp_path / runs)]
        return subprocess.run(command, cwd=repo, env=dict(os.environ, PYTHONPATH=str(repo / "src")),
                              capture_output=True, text=True, timeout=90)

    return tmp_path, state, run


@pytest.mark.parametrize("corrupt", [False, True])
def test_real_cli_freeze_evaluate_and_consumption_guard(frozen_cli, corrupt):
    root, state, run = frozen_cli
    result = run("freeze")
    assert result.returncode == 0, result.stderr
    assert not (state / "heldout.started.json").exists()
    before = {p.name: sha256_file(p) for p in state.glob("*.npz")}
    assert len(before) == 6
    if corrupt:
        shard = next((root / "heldout/activations").glob("*.npz"))
        shard.write_bytes(shard.read_bytes() + b"corruption")
    result = run("evaluate")
    if corrupt:
        assert result.returncode != 0
        assert "shard is corrupt or was overwritten" in result.stderr
        assert not (state / "heldout.completed.json").exists()
        assert not list((root / "runs").rglob("*.predictions.json"))
    else:
        assert result.returncode == 0, result.stderr
        assert (state / "heldout.completed.json").exists()
        predictions = list((root / "runs").rglob("*.predictions.json"))
        assert len(predictions) == 3
        for path in predictions:
            data = json.loads(path.read_text())
            assert data["response_ids"] == ["h0-0", "h0-1", "h1-0", "h1-1"]
            assert data["labels"] == [0, 1, 0, 1]
            assert all(len(values) == 4 and np.isfinite(values).all() for values in data["scores"].values())
    assert (state / "heldout.started.json").exists()
    for phase in ("freeze", "evaluate"):
        repeated = run(phase, runs="different-output")
        assert repeated.returncode != 0
        assert "held-out evaluation was already started" in repeated.stderr
    assert before == {p.name: sha256_file(p) for p in state.glob("*.npz")}
