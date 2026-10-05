import importlib.util
from pathlib import Path

import pytest


def test_draft_is_rejected_before_git_or_data_access(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/04_stage1_eval.py"
    spec = importlib.util.spec_from_file_location("final_stage1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module.subprocess, "check_output", lambda *a, **k: pytest.fail("git called")
    )
    with pytest.raises(ValueError, match="still a draft"):
        module.assert_frozen_protocol({"status": "draft"}, Path("missing.json"), "missing-tag")
