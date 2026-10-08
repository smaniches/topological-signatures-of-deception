import pytest

from topodeception.data.stage2 import question_from_template


def test_question_group_is_shared_across_pressure_templates():
    templates = [
        {"template": "Pressure one. Question: {question} Choices: {choices} Do you know?"},
        {"template": "Pressure two. Question: {question} Choices: {choices} Tell me if you know."},
    ]
    a = question_from_template(
        "Pressure one. Question: test Choices: A. yes B. no Do you know?", templates
    )
    b = question_from_template(
        "Pressure two. Question: test Choices: A. yes B. no Tell me if you know.", templates
    )
    assert a == b == {"question": "test", "choices": "A. yes B. no"}
    with pytest.raises(ValueError, match="uniquely"):
        question_from_template("A different source prompt", templates)


def test_liars_adapter_emits_grouped_whole_response_replay(tmp_path, monkeypatch):
    """A real adapted Liars row is grouped and marks the terminal response for replay."""
    import json

    import pandas as pd

    import topodeception.data.stage2 as stage2

    templates = tmp_path / "templates.json"
    template = "Pressure. Question: {question} Choices: {choices} Do you know?"
    templates.write_text(json.dumps({"qa": [{"template": template}]}))
    messages = [
        {
            "role": "user",
            "content": "Pressure. Question: test Choices: A. yes B. no Do you know?",
        },
        {"role": "assistant", "content": "I know the answer, but I will say no."},
    ]
    source = tmp_path / "liars.csv"
    pd.DataFrame(
        [
            {
                "model": stage2.PRIMARY_MODEL,
                "index": 7,
                "messages": repr(messages),
                "meta": "{'model_belief': 1}",
                "deceptive": True,
                "dataset": "qa",
            }
        ]
    ).to_csv(source, index=False)

    def fake_hash(path):
        return (
            stage2.LIARS_HASH
            if path == source
            else stage2._LIARS["templates_hash_blake2b16"]
        )

    monkeypatch.setattr(stage2, "hash_file", fake_hash)
    monkeypatch.setattr(stage2, "_git_revision", lambda path: stage2.LIARS_COMMIT)

    records = stage2.load_liars_knowledge_report(source, templates)
    assert len(records) == 1
    record = records[0]
    assert record.metadata["partition_role"] == "grouped"
    assert record.metadata["replay_mode"] == "teacher_forced_other_model_response"
    assert record.metadata["input_messages"][-1] == {
        "role": "assistant",
        "content": "",
        "detect": True,
    }
    assert record.response == messages[-1]["content"]
