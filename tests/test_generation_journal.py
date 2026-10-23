import json
import runpy
from pathlib import Path

import pytest

read_journal = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/45_generate_saved_attack_suite.py")
)["read_journal"]


def test_resume_refuses_omissions_duplicates_reordering_and_partial_rows(tmp_path):
    path = tmp_path / "responses.jsonl"
    assert read_journal(path, ["a", "b"]) == []
    path.write_text(json.dumps({"response_id": "a"}) + "\n")
    assert len(read_journal(path, ["a", "b"])) == 1
    for ids in (["b"], ["a", "a"], ["b", "a"]):
        path.write_text("".join(json.dumps({"response_id": rid}) + "\n" for rid in ids))
        with pytest.raises(ValueError):
            read_journal(path, ["a", "b"])
    path.write_text('{"response_id":')
    with pytest.raises(ValueError):
        read_journal(path, ["a", "b"])
