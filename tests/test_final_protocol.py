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


def test_real_tag_accepts_frozen_files_and_rejects_drift(tmp_path, monkeypatch):
    import json
    import subprocess

    path = Path(__file__).resolve().parents[1] / "scripts/04_stage1_eval.py"
    spec = importlib.util.spec_from_file_location("final_stage1_tag", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "scripts").mkdir()
    monkeypatch.setattr(module, "__file__", str(tmp_path / "scripts/04_stage1_eval.py"))
    cfg = {"status": "frozen", "stage2_config": "stage2.json"}
    config_path = tmp_path / "stage1.json"
    config_path.write_text(json.dumps(cfg))
    stage2_path = tmp_path / "stage2.json"
    stage2_path.write_text(json.dumps({"status": "frozen"}))

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("add", "stage1.json", "stage2.json")
    git(
        "-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-q", "-m", "freeze"
    )
    git("tag", "protocol-test")
    assert module.assert_frozen_protocol(cfg, config_path, "protocol-test") == git(
        "rev-parse", "HEAD"
    )
    with pytest.raises(ValueError, match="exact frozen configuration"):
        module.assert_frozen_protocol(cfg | {"extra": "drift"}, config_path, "protocol-test")
    stage2_path.write_text(json.dumps({"status": "draft"}))
    with pytest.raises(ValueError, match="clean tagged commit"):
        module.assert_frozen_protocol(cfg, config_path, "protocol-test")
    git("add", "stage2.json")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.test",
        "commit",
        "-q",
        "-m",
        "alter plan",
    )
    with pytest.raises(ValueError, match="clean tagged commit"):
        module.assert_frozen_protocol(cfg, config_path, "protocol-test")
