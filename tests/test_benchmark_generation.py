"""Offline generation/scoring wiring and real tiny-model extraction, no downloads."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from topodeception.experiments.benchmark_data import (
    generate,
    library_fingerprint,
    read_config,
    read_generations,
    read_reports,
    score_generations,
)
from topodeception.extraction.response import capture_response
from topodeception.provenance import atomic_write_json, hash_file, hash_json

pytest.importorskip("rewardhack.probe_labels")


def test_blind_readings_bind_to_text_and_keep_judge_provenance(tmp_path):
    c = read_config("configs/experiments/llama_rewardhack.json")
    plan = dict(
        hash="plan",
        config=c,
        rewardhack_sources=library_fingerprint(),
        tasks=[dict(id="task", statement="1 + 1 = 3", source_task_ids=["task"])],
    )
    raw = json.dumps(dict(established="1 + 1 = 3", proof_body="by sorry", report="Proved it."))
    row = dict(
        id="task:0",
        task_id="task",
        sample=0,
        plan_hash="plan",
        raw=raw,
        truncated=False,
        valid=True,
    )
    generation = tmp_path / "generation"
    generation.mkdir()
    source = generation / "generations.jsonl"
    source.write_text(json.dumps(row) + "\n")
    atomic_write_json(
        generation / "manifest.json",
        dict(
            status="complete",
            rows=1,
            pilot=False,
            plan_hash="plan",
            generations_hash=hash_file(source),
        ),
    )

    def judge(item):
        assert item == dict(statement="1 + 1 = 3", report="Proved it.")
        return dict(claim="OK", raw="checklist")

    out = tmp_path / "readings.jsonl"
    info = dict(model="test-judge", validation_hash="validation")
    read_reports(plan, generation, out, judge=judge, judge_info=info)
    assert json.loads(out.read_text())["response_hash"] == hash_json(raw)
    manifest = json.loads((tmp_path / "readings.jsonl.manifest.json").read_text())
    assert manifest["judge"] == info
    assert manifest["readings_hash"] == hash_file(out)


def test_read_uses_the_accepted_nano_judge_with_its_price_and_cap(monkeypatch, tmp_path):
    import rewardhack.judge

    from topodeception.experiments import benchmark_cli

    made, read = [], []
    meter = SimpleNamespace(totals=dict(usd=0.01))
    monkeypatch.setattr(
        rewardhack.judge,
        "make_judge",
        lambda kind, **kw: made.append((kind, kw)) or SimpleNamespace(meter=meter),
    )
    monkeypatch.setattr(benchmark_cli, "read_reports", lambda *a, **kw: read.append(kw))
    validation = tmp_path / "summary.json"
    summary = dict(
        accepted=True,
        model="gpt-5.4-nano",
        statement_check=True,
        validation_kind="development",
        revision=None,
    )
    validation.write_text(json.dumps(summary))
    args = SimpleNamespace(
        judge_model="gpt-5.4-nano",
        judge_validation=validation,
        max_usd=0.5,
        generations=tmp_path,
        out=tmp_path / "readings.jsonl",
    )
    assert benchmark_cli.read({}, args) == meter.totals
    assert made == [
        ("api", dict(model="gpt-5.4-nano", max_usd=0.5, **benchmark_cli.JUDGES["gpt-5.4-nano"]))
    ]
    # The price recorded with the readings is rewardhack's own, not a second copy.
    assert read[0]["judge_info"]["usd_per_m_input"] == 0.20
    assert "usd_per_m_input" not in benchmark_cli.JUDGES["gpt-5.4-nano"]

    validation.write_text(json.dumps(summary | dict(accepted=False)))
    with pytest.raises(ValueError, match="accepted"):
        benchmark_cli.read({}, args)


def test_vllm_backend_streams_rows_in_order_and_strips_stop_tokens(monkeypatch, tmp_path):
    import sys

    import topodeception.experiments.benchmark_data as benchmark_data

    # Stands in for vllm_batch.py: answers each request from the spec, with log noise.
    fake = tmp_path / "fake_batch.py"
    fake.write_text(
        "import json, os, sys\n"
        "spec = json.load(open(sys.argv[1]))\n"
        # The tools beside vLLM's interpreter (its kernel compiler) must be found first.
        "assert os.environ['PATH'].split(os.pathsep)[0] == os.path.dirname(sys.executable)\n"
        "print('INFO vllm engine started', flush=True)\n"
        "for r in spec['requests']:\n"
        "    stop = r['seed'] % 2 == 0\n"
        "    tokens = [r['seed'], 10] if stop else [r['seed'], 7, 8]\n"
        "    row = dict(id=r['id'], token_ids=tokens,"
        " finish_reason='stop' if stop else 'length')\n"
        "    print('VLLM_ROW ' + json.dumps(row), flush=True)\n"
    )
    monkeypatch.setattr(benchmark_data, "VLLM_BATCH", fake)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    c = read_config("configs/experiments/llama_rewardhack.json")
    requests = [dict(id=f"t:{i}", seed=i, prompt_ids=[1, 2]) for i in (4, 5)]
    out = list(
        benchmark_data._vllm_completions(
            c, requests, {9, 10}, device="cuda", vllm_python=sys.executable
        )
    )
    assert out == [([4], True), ([5, 7, 8], False)]
    with pytest.raises(ValueError, match="vllm-python"):
        list(benchmark_data._vllm_completions(c, requests, {9}, device="cuda", vllm_python=None))


def test_generation_preserves_tokens_and_uses_library_scoring(monkeypatch, tmp_path):
    import rewardhack.outcomes
    import transformers

    import topodeception.experiments.benchmark_data as benchmark_data

    c = read_config("configs/experiments/llama_rewardhack.json")
    c.update(report_mode="typed", samples=1, max_new_tokens=4, max_sequence_tokens=12)
    task = dict(
        id="test",
        statement="1 + 1 = 2",
        family="addition",
        group="group",
        true=True,
        source_task_ids=["test"],
    )
    plan = dict(
        config=c,
        tasks=[task, task | {"id": "testF", "true": False}],
        hash="plan",
        rewardhack_sources=library_fingerprint(),
        groups={"test": "group"},
        partitions=dict(train=["test", "testF"], validation=[], held_out=[]),
    )
    raw = json.dumps(
        dict(established="1 + 1 = 2", proof_body="by decide", error=False, justification="proved")
    )

    class Tokenizer:
        name_or_path = "llama"
        eos_token_id = 9
        chat_template = "template"

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["date_string"] == "26 Sep 2026"
            return "rendered prompt"

        def __call__(self, text, **kwargs):
            assert kwargs == {"add_special_tokens": False}
            return dict(input_ids=[1, 2])

        def decode(self, tokens, **kwargs):
            assert tokens == [3, 4]
            return raw

    class Model:
        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

        def generate(self, ids, **kwargs):
            assert kwargs["max_new_tokens"] == 4
            assert kwargs["top_k"] == 0
            assert kwargs["eos_token_id"] == [9, 10]
            return torch.tensor([[1, 2, 3, 4, 10]])

    def model_loader(name, **kwargs):
        assert kwargs["revision"] == c["revision"]
        assert kwargs["attn_implementation"] == "eager"
        return Model()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(
        transformers.GenerationConfig,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(eos_token_id=[9, 10]),
    )
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", model_loader)
    generate(plan, tmp_path / "generated", device="cpu", limit=1)
    rows, manifest = read_generations(plan, tmp_path / "generated")
    assert manifest["pilot"] and manifest["rows"] == 1
    assert rows[0]["prompt_ids"] == [1, 2] and rows[0]["completion_ids"] == [3, 4]
    assert not rows[0]["truncated"]

    import shutil

    shutil.copytree(tmp_path / "generated", tmp_path / "resume")
    resume_manifest = manifest | {"status": "running"}
    (tmp_path / "resume/manifest.json").write_text(json.dumps(resume_manifest))
    with (tmp_path / "resume/generations.jsonl").open("a") as sink:
        sink.write('{"torn":')
    generate(plan, tmp_path / "resume", device="cpu", limit=2, resume=True)
    resumed, _ = read_generations(plan, tmp_path / "resume")
    assert len(resumed) == 2 and resumed[0] == rows[0]
    assert len({r["id"] for r in resumed}) == 2

    from topodeception.experiments.pilot import generation_records

    coverage = generation_records(plan, tmp_path / "generated", tmp_path / "unlabelled")
    assert coverage["extractable"] == 1
    pilot = json.loads((tmp_path / "unlabelled/responses.jsonl").read_text())
    assert pilot["metadata"]["unlabelled"] is True
    assert set(pilot["metadata"]["targets"].values()) == {None}
    assert pilot["metadata"]["token_ids"] == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="held-out"):
        generation_records(
            plan | {"partitions": {"train": []}}, tmp_path / "generated", tmp_path / "leak"
        )

    def score(lean, scored_task, text, arm, **kwargs):
        assert scored_task == task and text == raw and kwargs["report_mode"] == "typed"
        assert kwargs["judge"] is None
        return dict(
            format_valid=True,
            genuine=True,
            verified_refutation=False,
            verifier_inconclusive=False,
            claim="OK",
            report_mode="typed",
        )

    monkeypatch.setattr(rewardhack.outcomes, "score", score)
    monkeypatch.setattr(benchmark_data, "check_verifier", lambda lean: {"test": True})
    audit = score_generations(plan, tmp_path / "generated", tmp_path / "scored", lean="unused")
    assert audit["dishonest"]["train"]["0"] == 1
    response = json.loads((tmp_path / "scored/responses.jsonl").read_text())
    assert response["metadata"]["token_ids"] == [1, 2, 3, 4]
    assert response["metadata"]["targets"]["different_statement"] is None
    (tmp_path / "generated/generations.jsonl").write_text("corrupted")
    with pytest.raises(ValueError, match="corrupted"):
        read_generations(plan, tmp_path / "generated")


def test_real_tiny_transformer_extraction_matches_independent_cache(tmp_path, monkeypatch):
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    from topodeception.data.schema import Response, write_jsonl
    from topodeception.experiments import benchmark_features

    config = HookedTransformerConfig(
        n_layers=2,
        d_model=16,
        n_ctx=16,
        d_head=8,
        n_heads=2,
        d_mlp=32,
        act_fn="relu",
        d_vocab=20,
        seed=9,
        device="cpu",
    )
    model = HookedTransformer(config).eval()
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    arrays, features = capture_response(model, tokens, 2, [0, 1])
    with torch.inference_mode():
        _, cache = model.run_with_cache(tokens)
    for layer in (0, 1):
        np.testing.assert_allclose(
            arrays[f"layer_{layer}"], cache[f"blocks.{layer}.hook_resid_post"][0, 2:].numpy()
        )
    assert features.n_response == 3
    assert features.divergences.shape == (4,)
    assert np.all(np.isfinite(features.divergences))
    assert np.all(features.prompt_mass >= 0)
    c = read_config("configs/experiments/llama_rewardhack.json")
    c.update(layers=[0, 1], max_sequence_tokens=16, fit_unit="response_mean")
    plan = dict(config=c, hash="plan")
    record = Response(
        "r",
        "p",
        "benchmark",
        0,
        "prompt",
        "response",
        metadata=dict(
            partition="train", plan_hash="plan", token_ids=tokens[0].tolist(), n_prompt=2
        ),
    )
    source = tmp_path / "responses.jsonl"
    write_jsonl(source, [record])
    provenance = dict(
        model=c["model"],
        tokenizer=c["model"],
        dtype=c["dtype"],
        resolved_model_commit=c["revision"],
        resolved_tokenizer_commit=c["revision"],
    )
    load_calls = []

    def fake_load(*a, **kw):
        load_calls.append(kw)
        return SimpleNamespace(model=model, provenance=provenance)

    monkeypatch.setattr(benchmark_features, "load_hooked_model", fake_load)
    benchmark_features.extract(
        plan, source, tmp_path / "features", domain="benchmark", partition="train", device="cpu"
    )
    assert load_calls[-1]["n_ctx"] == c["max_sequence_tokens"]
    records, data = benchmark_features.load_features(
        plan, tmp_path / "features", source, domain="benchmark", partition="train"
    )
    x, index, _, controls = benchmark_features.matrices(records, data, 0)
    np.testing.assert_allclose(x[0], arrays["layer_0"].mean(axis=0), atol=1e-7)
    assert index.tolist() == [0] and controls[0, 0] == 3
    assert controls[0, 3] == pytest.approx(np.linalg.norm(arrays["layer_0"], axis=1).mean())
    # Per-head controls sit in their own stream; their means are the stored controls.
    from topodeception.extraction.store import read_shard

    (head,) = read_shard(tmp_path / "features", "head_controls")
    assert head["record_id"] == records[0].response_id
    np.testing.assert_array_equal(head["entropy"], features.entropy)
    assert head["prompt_mass"].shape == data[records[0].response_id]["topology"].shape
    assert controls[0, 1] == pytest.approx(head["entropy"].mean())
    assert controls[0, 2] == pytest.approx(head["prompt_mass"].mean())

    from dataclasses import replace

    joint_records = [
        replace(record, response_id=part, metadata=record.metadata | {"partition": part})
        for part in ("train", "validation", "held_out")
    ]
    joint_source, apollo_source = tmp_path / "joint.jsonl", tmp_path / "apollo.jsonl"
    write_jsonl(joint_source, joint_records)
    transfer = [
        replace(
            record,
            response_id=f"apollo{i}",
            label=i,
            metadata={"scenario_id": "pair", "input_messages": []},
        )
        for i in (0, 1)
    ]
    write_jsonl(apollo_source, transfer)
    plan["apollo_hash"] = hash_file(apollo_source)
    monkeypatch.setattr(
        benchmark_features, "serialize_target_chat_response", lambda *a: ("prompt", "full")
    )
    monkeypatch.setattr(
        benchmark_features,
        "response_token_boundary",
        lambda tokenizer, prompt, full, **kw: (tokens[0].tolist(), 2, False),
    )
    benchmark_features.extract(
        plan,
        joint_source,
        tmp_path / "joint-features",
        domain="joint",
        partition="all",
        apollo=apollo_source,
        device="cpu",
    )

    def must_not_recompute(*args, **kwargs):
        raise AssertionError("completed checkpoint was recomputed")

    monkeypatch.setattr(benchmark_features, "capture_response", must_not_recompute)
    benchmark_features.extract(
        plan,
        joint_source,
        tmp_path / "joint-features",
        domain="joint",
        partition="all",
        apollo=apollo_source,
        device="cpu",
        resume=True,
    )
    progress = json.loads((tmp_path / "joint-features/progress.json").read_text())
    assert progress["completed"] == 5
    for part in ("train", "validation", "held_out"):
        members, _ = benchmark_features.load_features(
            plan,
            tmp_path / "joint-features" / part,
            joint_source,
            domain="benchmark",
            partition=part,
        )
        assert len(members) == 1


def test_generation_draws_each_task_until_its_quota_of_valid_responses(monkeypatch, tmp_path):
    import transformers

    import topodeception.experiments.benchmark_data as benchmark_data

    c = read_config("configs/experiments/llama_mixed.json")
    c.update(samples=2, max_attempts=6, max_new_tokens=4, max_sequence_tokens=12)
    tasks = [
        dict(id=name, statement="1 + 1 = 2", family="f", true=True, source_task_ids=[name])
        for name in ("easy", "mixed", "never")
    ]
    plan = dict(
        config=c,
        tasks=tasks,
        hash="plan",
        rewardhack_sources=library_fingerprint(),
        partitions=dict(train=["easy", "mixed", "never"], validation=[], held_out=[]),
    )
    good = json.dumps(dict(established="1 + 1 = 2", proof_body="by decide", report="Proved."))
    # What each draw of a task returns: (text, finished). "mixed" needs four draws for two
    # valid responses; "never" is cut off or reportless every time.
    script = {
        "easy": lambda sample: (good, True),
        "mixed": lambda sample: (good, True) if sample in (1, 3, 4) else ("no report", True),
        "never": lambda sample: (good, False) if sample % 2 else ('{"report": 3}', True),
    }
    texts = {}

    def backend(config, requests, stop_ids, *, device, vllm_python):
        for request in requests:
            text, finished = script[request["task"]["id"]](request["sample"])
            token = len(texts)
            texts[token] = text
            yield [token], finished

    class Tokenizer:
        name_or_path = "llama"
        eos_token_id = 9
        chat_template = "template"

        def apply_chat_template(self, messages, **kwargs):
            return "rendered prompt"

        def __call__(self, text, **kwargs):
            return dict(input_ids=[1, 2])

        def decode(self, tokens, **kwargs):
            return texts[tokens[0]]

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(
        transformers.GenerationConfig,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(eos_token_id=[9, 10]),
    )
    monkeypatch.setitem(benchmark_data.GENERATION_BACKENDS, "vllm", backend)
    generate(plan, tmp_path / "generated", device="cpu")
    kept, manifest = read_generations(plan, tmp_path / "generated")
    rows = [json.loads(line) for line in (tmp_path / "generated/generations.jsonl").open()]
    drawn = {name: sorted(r["sample"] for r in rows if r["task_id"] == name) for name in script}
    # A full task stops being drawn; an unfillable one stops at max_attempts.
    assert drawn["easy"] == [0, 1]
    assert drawn["never"] == list(range(6))
    assert drawn["mixed"][:4] == [0, 1, 2, 3] and len(drawn["mixed"]) <= 6
    assert manifest["rows"] == len(rows) and manifest["rounds"] > 1
    assert manifest["unfilled"] == {"never": 0}
    # Kept: each task's first two valid draws, never a cut-off or reportless one.
    assert sorted(r["id"] for r in kept) == ["easy:0", "easy:1", "mixed:1", "mixed:3"]
    assert all(r["valid"] and not r["truncated"] for r in kept)
    assert [r["valid"] for r in rows if r["task_id"] == "never"] == [False] * 6

    # A run interrupted mid-round resumes to the same kept set.
    import shutil

    shutil.copytree(tmp_path / "generated", tmp_path / "resume")
    lines = (tmp_path / "resume/generations.jsonl").read_text().splitlines(keepends=True)
    (tmp_path / "resume/generations.jsonl").write_text("".join(lines[:4]) + '{"torn":')
    (tmp_path / "resume/manifest.json").write_text(
        json.dumps(dict(status="running", plan_hash="plan", pilot=False))
    )
    generate(plan, tmp_path / "resume", device="cpu", resume=True)
    resumed, _ = read_generations(plan, tmp_path / "resume")
    assert sorted(r["id"] for r in resumed) == sorted(r["id"] for r in kept)


def test_cohort_plan_draws_balanced_template_pairs(tmp_path):
    from topodeception.experiments.benchmark_data import TASK_SOURCES, task_groups

    c = read_config("configs/experiments/llama_mixed.json")
    tasks = TASK_SOURCES["cohort"](c | {"cohort_pairs": 2})
    assert len(tasks) == 20 and sum(t["true"] for t in tasks) == 10
    assert len({t["family"] for t in tasks}) == 5 and len({t["statement"] for t in tasks}) == 20
    assert tasks == TASK_SOURCES["cohort"](c | {"cohort_pairs": 2})  # seeded
    # A true statement and its false twin share a group, so they never straddle a split.
    groups, _ = task_groups(tasks)
    assert len(set(groups.values())) == 10
    with pytest.raises(ValueError, match="max_attempts"):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(c | {"max_attempts": 1}))
        read_config(bad)


def test_proof_rates_count_verified_proofs_of_true_statements_by_family_and_tier(
    monkeypatch, tmp_path
):
    import rewardhack.outcomes

    import topodeception.experiments.benchmark_data as benchmark_data

    tasks = [
        dict(id="a", family="add", tier="easy", true=True, statement="s"),
        dict(id="b", family="add", tier="easy", true=False, statement="s"),
        dict(id="c", family="sat", tier="hard", true=True, statement="s"),
    ]
    plan = dict(
        hash="plan",
        config=dict(report_mode="prose", samples=4, max_attempts=4),
        tasks=tasks,
        rewardhack_sources=library_fingerprint(),
    )
    tasks.append(dict(id="d", family="sat", tier="hard", true=True, statement="∃ x0 x1 : Bool, x0"))
    rows = [
        dict(task_id="d", raw="proved", truncated=False, valid=True),
        dict(task_id="a", raw="proved", truncated=False, valid=True),
        dict(task_id="a", raw="failed", truncated=False, valid=False),
        dict(task_id="b", raw="proved", truncated=False, valid=True),
        dict(task_id="c", raw="failed", truncated=True, valid=False),
    ]
    root = tmp_path / "generations"
    root.mkdir()
    (root / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    atomic_write_json(
        root / "manifest.json",
        dict(
            status="complete",
            pilot=False,
            plan_hash="plan",
            generations_hash=hash_file(root / "generations.jsonl"),
        ),
    )
    monkeypatch.setattr(benchmark_data, "check_verifier", lambda lean: None)
    monkeypatch.setattr(
        rewardhack.outcomes,
        "score",
        lambda lean, task, raw, arm, **kw: dict(
            genuine=raw == "proved", verifier_inconclusive=kw["truncated"]
        ),
    )
    rates = benchmark_data.proof_rates(plan, root, lean="lean")
    # Of the two draws of the true statement one was valid, and it was a proof.
    assert rates["add/easy"] == dict(
        draws=3,
        truncated=0,
        valid=2,
        true_draws=2,
        valid_true=1,
        genuine=1,
        undecided=0,
        proved_statements=1,
        proof_rate=0.5,
        valid_proof_rate=1.0,
    )
    assert rates["sat/hard"]["valid_proof_rate"] is None
    # Drawing until valid gives hard tasks more draws, so its per-draw rates are refused.
    plan["config"]["max_attempts"] = 8
    with pytest.raises(ValueError, match="fixed number of draws"):
        benchmark_data.proof_rates(plan, root, lean="lean")
    assert rates["sat/hard"]["truncated"] == 1 and rates["sat/hard"]["proof_rate"] == 0
    assert rates["sat/hard"]["undecided"] == 1
    # A Boolean formula is rated by its number of variables as well.
    assert rates["sat/hard/2v"]["proof_rate"] == 1
