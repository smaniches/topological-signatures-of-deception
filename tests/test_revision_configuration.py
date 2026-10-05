import hashlib

import pytest

from topodeception.configuration import load_config
from topodeception.data import apollo_contracts as adapters


def test_supplemental_records_separate_actual_and_pinned_revision(tmp_path, monkeypatch):
    dataset = "repe_honesty"
    path = tmp_path / adapters.SOURCE_PATHS[dataset]
    path.parent.mkdir(parents=True)
    path.write_text("statement,label\nOne two three four five six seven eight,1\n")
    monkeypatch.setitem(adapters.SOURCE_SHA256, dataset, hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(adapters, "_git_revision", lambda path: "actual-checkout")
    records = adapters.adapt_apollo(tmp_path, dataset).records
    assert {r.metadata["source_commit"] for r in records} == {"actual-checkout"}
    assert {r.metadata["source_pinned_commit"] for r in records} == {adapters.SOURCE_COMMIT}
    monkeypatch.setattr(adapters, "_git_revision", lambda path: None)
    assert all(r.metadata["source_commit"] is None for r in adapters.adapt_apollo(tmp_path, dataset).records)
    path.write_text("corrupt source")
    with pytest.raises(ValueError, match="SHA-256"):
        adapters.adapt_apollo(tmp_path, dataset)


def test_configuration_resolution_does_not_depend_on_cwd(tmp_path, monkeypatch):
    expected = load_config("configs/data/apollo.json")
    monkeypatch.chdir(tmp_path)
    assert load_config("configs/data/apollo.json") == expected
