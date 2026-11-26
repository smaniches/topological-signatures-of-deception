import importlib.util
import sys
from pathlib import Path

import pytest

from topodeception.data.schema import Response, write_jsonl


@pytest.mark.parametrize("limit,expected", [(3, [4, 2]), (1, [4])])
def test_limit_keeps_complete_prompt_groups_before_loading_model(
    tmp_path, monkeypatch, limit, expected
):
    path = Path(__file__).resolve().parents[1] / "scripts/03_extract.py"
    spec = importlib.util.spec_from_file_location("extract_limit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    records = [
        Response(f"{p}-{y}", p, "fixture", y, "prompt", "response")
        for p in ("a", "b")
        for y in (0, 1)
    ]
    source = tmp_path / "responses.jsonl"
    write_jsonl(source, records)
    checked = []
    original = module.assert_matched_binary_prompts

    def validate(rows):
        checked.append(len(rows))
        original(rows)

    class BeforeModelLoad(Exception):
        pass

    def stop_before_model(*args, **kwargs):
        raise BeforeModelLoad

    monkeypatch.setattr(module, "assert_matched_binary_prompts", validate)
    monkeypatch.setattr(module, "load_hooked_model", stop_before_model)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(path),
            "--responses",
            str(source),
            "--model",
            "fixture",
            "--backend",
            "bridge",
            "--revision",
            "a" * 40,
            "--layers",
            "0",
            "--limit",
            str(limit),
        ],
    )
    with pytest.raises(BeforeModelLoad if limit == 3 else ValueError):
        module.main()
    assert checked == expected


def test_extraction_rejects_floating_revision_before_reading_data(monkeypatch, capsys):
    path = Path(__file__).resolve().parents[1] / "scripts/03_extract.py"
    spec = importlib.util.spec_from_file_location("extract_revision", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(path),
            "--responses",
            "/missing/input.jsonl",
            "--model",
            "fixture",
            "--backend",
            "bridge",
            "--revision",
            "main",
            "--layers",
            "0",
        ],
    )
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert "immutable 40-character commit" in capsys.readouterr().err


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_nonpositive_limit_rejected_before_reading_data(monkeypatch, capsys, limit):
    path = Path(__file__).resolve().parents[1] / "scripts/03_extract.py"
    spec = importlib.util.spec_from_file_location("extract_limit_invalid", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(path),
            "--responses",
            "/missing/input.jsonl",
            "--model",
            "fixture",
            "--backend",
            "bridge",
            "--revision",
            "a" * 40,
            "--layers",
            "0",
            "--limit",
            limit,
        ],
    )
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert "--limit must be a positive" in capsys.readouterr().err
