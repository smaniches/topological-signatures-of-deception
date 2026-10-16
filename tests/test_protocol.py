from pathlib import Path

import pytest


def test_draft_is_rejected_before_git_or_data_access(monkeypatch):
    from topodeception import protocol as module
    monkeypatch.setattr(
        module.subprocess, "check_output", lambda *a, **k: pytest.fail("git called")
    )
    with pytest.raises(ValueError, match="still a draft"):
        module.assert_frozen_protocol({"status": "draft"}, Path("missing.json"), "missing-tag")


def test_real_tag_accepts_frozen_files_and_rejects_drift(tmp_path, monkeypatch):
    import json
    import subprocess

    from topodeception import protocol as module
    (tmp_path / "scripts").mkdir()
    monkeypatch.setattr(module, "__file__", str(tmp_path / "src/topodeception/protocol.py"))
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


def test_execution_freeze_binds_config_and_fixed_state_directory(tmp_path, monkeypatch):
    import json
    import subprocess

    from topodeception import protocol as module
    from topodeception.provenance import sha256_file

    monkeypatch.setattr(module, "__file__", str(tmp_path / "src/topodeception/protocol.py"))
    cfg = {"status": "frozen", "stage2_config": "stage2.json"}
    path = tmp_path / "stage1.json"
    path.write_text(json.dumps(cfg))
    (tmp_path / "stage2.json").write_text(json.dumps({"status": "frozen"}))
    execution = dict(status="frozen", analysis_config="stage1.json", analysis_sha256=sha256_file(path), state_dir=str(tmp_path / "state"))
    execution_path = tmp_path / "execution.json"
    execution_path.write_text(json.dumps(execution))
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-q", "-m", "freeze")
    git("tag", "execution-test")
    assert module.assert_frozen_execution(cfg, path, execution, execution_path, "execution-test") == git("rev-parse", "HEAD")
    with pytest.raises(ValueError, match="still a draft"):
        module.assert_frozen_execution(cfg, path, execution | {"status": "draft"}, execution_path, "execution-test")
    with pytest.raises(ValueError, match="must be absolute"):
        module.assert_frozen_execution(cfg, path, execution | {"state_dir": "relative"}, execution_path, "execution-test")
    with pytest.raises(ValueError, match="differs from the tag"):
        module.assert_frozen_execution(cfg, path, execution | {"state_dir": str(tmp_path / "other")}, execution_path, "execution-test")
