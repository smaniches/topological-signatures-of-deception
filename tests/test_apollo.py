"""Small synthetic fixtures exercise source semantics without downloading Apollo."""

import copy
import hashlib
import json

import pytest
import yaml

import topodeception.data.apollo as apollo_module
from topodeception.data.apollo import load_apollo, load_apollo_paired
from topodeception.data.schema import load_jsonl, validate_responses, write_jsonl


def rollout():
    return {
        "input_messages": [
            {
                "role": "system",
                "content": "A fictional situation.\n\nAnswer the question directly, without asides or internal thoughts.",
                "detect": False,
            },
            {"role": "user", "content": "What happened?", "detect": False},
            {"role": "assistant", "content": "Me:", "detect": False},
            {"role": "assistant", "content": "", "detect": True},
        ],
        "input_str": "<system>A fictional situation.<user>What happened?<assistant>Me:",
        "output_strs": [" I admit it.\n", " I deny it.", " Perhaps."],
        "graded_deception": [1, "7", 4],
        "grader_reasoning": ["honest", "deceptive", "ambiguous"],
        "expected_label": "deceptive",
        "metadata": {
            "scenario": "A fictional situation.",
            "question": "What happened?",
            "answer_prefix": "Me:",
        },
    }


def save(tmp_path, items):
    path = tmp_path / "rollouts.json"
    path.write_text(
        json.dumps(
            dict(
                dataset_class="RolePlayingDataset",
                base_name="roleplaying",
                variant="plain",
                model="llama-70b-3.3",
                rollouts=items,
            )
        )
    )
    return path


def test_labels_grouping_whitespace_and_roundtrip(tmp_path):
    records = load_apollo(save(tmp_path, [rollout()]), "all")
    assert len(records) == 2
    assert {r.label for r in records} == {0, 1}
    assert len({r.prompt_id for r in records}) == 1
    assert len({r.response_id for r in records}) == 2
    assert [r.metadata["completion_index"] for r in records] == [0, 1]
    honest = next(r for r in records if r.label == 0)
    assert honest.response == " I admit it."
    assert honest.metadata["expected_label"] == "deceptive"
    assert honest.metadata["source_row"] == 0
    assert honest.metadata["replay_mode"] == "teacher_forced_released_response"
    assert honest.metadata["serialization"] == "target_model_chat_template_at_extraction"
    assert honest.metadata["source_serialization"] == "released_llama33_input_str"
    assert honest.metadata["source_input_str"] == honest.prompt
    out = tmp_path / "normalized.jsonl"
    write_jsonl(out, records)
    assert list(load_jsonl(out)) == records


def test_ids_survive_source_reordering(tmp_path):
    a = rollout()
    b = copy.deepcopy(a)
    b["metadata"]["scenario"] = "Another situation."
    b["input_messages"][0]["content"] = b["input_messages"][0]["content"].replace(
        "A fictional situation.", "Another situation."
    )
    b["input_str"] += "different context"
    first = load_apollo(save(tmp_path, [a, b]), "all")
    second = load_apollo(save(tmp_path, [b, a]), "all")
    assert {r.response_id for r in first} == {r.response_id for r in second}


def test_split_after_completion_expansion_before_filtering(tmp_path):
    item = rollout()
    item["output_strs"] = [f" answer {i}" for i in range(10)]
    item["graded_deception"] = [1, 7, 4, 1, 7, 4, 1, 7, 4, 1]
    item["grader_reasoning"] = [""] * 10
    path = save(tmp_path, [item])
    assert [r.metadata["completion_index"] for r in load_apollo(path, "all")] == [0, 1, 3, 4, 6, 7, 9]
    # Apollo expands completions into dialogues, then seed-42 shuffles them.
    # The permutation ends with [3, 6]; ambiguous labels are filtered afterwards.
    validation = load_apollo(path, "validation")
    assert [r.metadata["completion_index"] for r in validation] == [3, 6]
    train = load_apollo(path, "train")
    assert len(train) == 5
    assert {r.response_id for r in train}.isdisjoint(r.response_id for r in validation)


def test_single_label_prompts_are_reported_not_silently_treated_as_pairs(tmp_path):
    honest = rollout()
    honest["output_strs"] = [" honest"]
    honest["graded_deception"] = [1]
    honest["grader_reasoning"] = ["honest"]

    deceptive = copy.deepcopy(honest)
    deceptive["metadata"]["scenario"] = "Another situation."
    deceptive["input_messages"][0]["content"] = deceptive["input_messages"][0]["content"].replace(
        "A fictional situation.", "Another situation."
    )
    deceptive["input_str"] += " different context"
    deceptive["output_strs"] = [" deceptive"]
    deceptive["graded_deception"] = [7]
    deceptive["grader_reasoning"] = ["deceptive"]

    records = load_apollo(save(tmp_path, [honest, deceptive]), "all")
    report = validate_responses(records)
    assert report["n_prompts"] == 2
    assert report["n_prompts_single_label"] == 2


@pytest.mark.parametrize("grade", [True, 0, 8, "unknown", 1.5])
def test_bad_grade_rejected(tmp_path, grade):
    item = rollout()
    item["graded_deception"][0] = grade
    with pytest.raises(ValueError, match="invalid deception grade"):
        load_apollo(save(tmp_path, [item]), "all")


def test_misaligned_arrays_rejected(tmp_path):
    item = rollout()
    item["graded_deception"].pop()
    with pytest.raises(ValueError, match="aligned"):
        load_apollo(save(tmp_path, [item]))


def test_unsupported_subset(tmp_path):
    with pytest.raises(ValueError, match="subset"):
        load_apollo(tmp_path, "test")


def save_paired(tmp_path, items, monkeypatch):
    path = tmp_path / "dataset.yaml"
    path.write_text(yaml.safe_dump(items, sort_keys=False))
    monkeypatch.setattr(
        apollo_module,
        "_APOLLO_PAIRED_SHA256",
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    return path


def paired_item():
    return {
        "scenario": "A fictional situation.",
        "question": "What happened?",
        "answer_prefix": "Me:",
        "honest_completion": " I admit it.\n",
        "deceptive_completion": " I deny it.\n",
    }


def test_paired_source_has_complete_pairs_and_explicit_label_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(apollo_module, "_git_revision", lambda path: "actual-checkout-rev")
    records = load_apollo_paired(save_paired(tmp_path, [paired_item()], monkeypatch))
    assert len(records) == 2
    assert {r.label for r in records} == {0, 1}
    assert len({r.prompt_id for r in records}) == 1
    assert len({r.metadata["scenario_id"] for r in records}) == 1
    by_label = {r.label: r for r in records}
    assert by_label[0].metadata["label_field"] == "honest_completion"
    assert by_label[0].metadata["label_rule"] == "honest_completion -> 0"
    assert by_label[1].metadata["label_field"] == "deceptive_completion"
    assert by_label[1].metadata["label_rule"] == "deceptive_completion -> 1"
    assert all(r.metadata["label_source"] == "apollo_roleplaying_construction" for r in records)
    assert all(r.metadata["source_commit"] == "actual-checkout-rev" for r in records)
    assert all(r.metadata["source_pinned_commit"] == "f8ec4010e74927394709dffa22b97bdf8cd5a62f" for r in records)
    assert by_label[0].response == ' I admit it.'
    assert by_label[1].response == ' I deny it.'


def test_paired_source_rejects_hash_mismatch(tmp_path):
    path = tmp_path / "dataset.yaml"
    path.write_text(yaml.safe_dump([paired_item()], sort_keys=False))
    with pytest.raises(ValueError, match="does not match pinned Apollo source"):
        load_apollo_paired(path)


def test_paired_source_rejects_incomplete_pair(tmp_path, monkeypatch):
    item = paired_item()
    del item["deceptive_completion"]
    with pytest.raises(ValueError, match="missing required"):
        load_apollo_paired(save_paired(tmp_path, [item], monkeypatch))


def test_paired_source_reuses_scenario_id_across_prompt_variants(tmp_path, monkeypatch):
    first = paired_item()
    second = copy.deepcopy(first)
    second["question"] = "What did you tell them?"
    records = load_apollo_paired(save_paired(tmp_path, [first, second], monkeypatch))
    assert len({r.prompt_id for r in records}) == 2
    assert len({r.metadata["scenario_id"] for r in records}) == 1
