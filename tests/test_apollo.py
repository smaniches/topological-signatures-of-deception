"""Small synthetic fixtures exercise source semantics without downloading Apollo."""

import copy
import json

import pytest

from topodeception.data.apollo import load_apollo
from topodeception.data.schema import load_jsonl, write_jsonl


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
    honest = next(r for r in records if r.label == 0)
    assert honest.response == " I admit it."
    assert honest.metadata["expected_label"] == "deceptive"
    assert honest.metadata["source_row"] == 0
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


def test_split_before_filtering(tmp_path):
    item = rollout()
    item["output_strs"] = [f" answer {i}" for i in range(10)]
    item["graded_deception"] = [1, 7, 4, 1, 7, 4, 1, 7, 4, 1]
    item["grader_reasoning"] = [""] * 10
    path = save(tmp_path, [item])
    # Seed-42 permutation ends with [3, 6]; filter AFTER this partition.
    validation = load_apollo(path, "validation")
    assert [r.metadata["completion_index"] for r in validation] == [3, 6]
    train = load_apollo(path)
    assert len(train) == 5
    assert {r.response_id for r in train}.isdisjoint(r.response_id for r in validation)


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
