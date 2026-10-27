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
    """Synthetic source with real CSV, content hashes and Git provenance."""
    import json
    import subprocess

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

    for args in (("init", "-q"), ("add", "."),
                 ("-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "fixture")):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    # Substitute expected fixture pins, never the hashing or Git reader implementation.
    monkeypatch.setattr(stage2, "LIARS_HASH", stage2.hash_file(source))
    monkeypatch.setattr(stage2, "LIARS_COMMIT", revision)
    monkeypatch.setitem(stage2._LIARS, "templates_hash_blake2b16", stage2.hash_file(templates))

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
    assert record.metadata["source_commit"] == revision
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="release hash"):
        stage2.load_liars_knowledge_report(source, templates)
