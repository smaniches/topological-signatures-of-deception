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


def test_liars_adapter_declares_grouped_extraction_role():
    """Stage 2 Liars rows are grouped examples, not matched binary prompt pairs."""
    from pathlib import Path

    source = Path("src/topodeception/data/stage2.py").read_text()
    assert '"partition_role": "grouped"' in source
