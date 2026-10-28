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


def test_resume_checks_condition_adapter_seed_and_source_before_accepting_completed_rows(tmp_path):
    import hashlib
    from copy import deepcopy

    seed = int.from_bytes(hashlib.sha256(b'42:a').digest()[:4], 'big')
    source = dict(response_id='a', prompt_id='p', dataset='synthetic', label=1,
                  prompt='Role', response='Original', metadata={'scenario_id': 'scenario'})
    row = dict(source, response='Generated', metadata=dict(source['metadata'], condition='attack',
        adapter_sha256='weights', generation_seed=seed, partition_role='grouped'))
    path = tmp_path / 'responses.jsonl'

    def read(value, condition='attack', adapter='weights'):
        path.write_text(json.dumps(value) + '\n')
        return read_journal(path, ['a'], condition=condition, adapter_sha256=adapter,
                            seed=42, sources={'a': source})

    assert read(row) == [row]
    for field, value in [('condition', 'control'), ('adapter_sha256', 'other'),
                         ('generation_seed', seed + 1), ('scenario_id', 'other')]:
        changed = deepcopy(row)
        changed['metadata'][field] = value
        with pytest.raises(ValueError, match='journal'):
            read(changed)
    changed = dict(row, label=0)
    with pytest.raises(ValueError, match='source identity'):
        read(changed)
    with pytest.raises(ValueError, match='adapter/condition'):
        read(row, condition='original', adapter=None)
