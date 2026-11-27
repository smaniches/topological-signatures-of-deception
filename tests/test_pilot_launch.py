import json
from types import SimpleNamespace

import pytest

from topodeception.experiments import pilot_launch
from topodeception.experiments.pilot import HARDWARE
from topodeception.provenance import hash_file


@pytest.fixture
def staged(tmp_path):
    (tmp_path / "pilot.tar.gz").write_bytes(b"fixture")
    (tmp_path / "payload").mkdir()
    (tmp_path / "payload/remote_job.sh").write_text("fixture")
    (tmp_path / "preflight.json").write_text(
        json.dumps(
            dict(
                capped_estimate_usd=25.456925,
                approved_usd=25.50,
                hourly_usd=2.701,
                hardware="rtx_pro_6000",
                gpus=1,
                min_vram_gib=90,
                model="meta-llama/Llama-3.1-8B-Instruct",
                mode="pilot",
                job_minutes=540,
                payload_hash=hash_file(tmp_path / "pilot.tar.gz"),
            )
        )
    )
    return tmp_path


def test_launch_arms_before_upload_and_keeps_token_out_of_command(staged, monkeypatch):
    calls = []
    monkeypatch.setenv("HFTOKEN", "test-private-value")
    monkeypatch.setattr(pilot_launch.time, "sleep", lambda _: None)
    monkeypatch.setattr(pilot_launch.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    pilot_launch.launch(staged, "example.test", 22, "pod1", pilot_launch.time.time())
    commands = [cmd[-1] for cmd, _ in calls]
    arm = next(i for i, c in enumerate(commands) if "--arm-only 900" in c)
    payload = next(i for i, c in enumerate(commands) if "cat >" in c and "pilot.tar.gz" in c)
    assert arm < payload
    assert all("test-private-value" not in c for c in commands)
    assert any(kw.get("input") == b"test-private-value" for _, kw in calls)
    assert any("REQUIRE_AUTOSTOP=1" in c and "32400" in c for c in commands)
    assert any("33030s" in c for c in commands)


def test_setup_failure_arms_immediate_repeated_removal(staged, monkeypatch):
    calls = []
    monkeypatch.setenv("HFTOKEN", "test-private-value")

    def run(cmd, **kwargs):
        calls.append(cmd[-1])
        if "mountpoint" in cmd[-1]:
            raise RuntimeError("volume absent")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pilot_launch.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="volume absent"):
        pilot_launch.launch(staged, "example.test", 22, "pod1", pilot_launch.time.time())
    assert "--arm-only 1" in calls[-1]


def test_full_launch_uses_authorized_72_hour_deadline(staged, monkeypatch):
    report = json.loads((staged / "preflight.json").read_text())
    report.update(mode="full", job_minutes=4320, capped_estimate_usd=195.65)
    (staged / "preflight.json").write_text(json.dumps(report))
    monkeypatch.setenv("HFTOKEN", "test-private-value")
    monkeypatch.setattr(pilot_launch.time, "sleep", lambda _: None)
    calls = []
    monkeypatch.setattr(pilot_launch.subprocess, "run", lambda cmd, **kw: calls.append(cmd[-1]))
    pilot_launch.launch(staged, "example.test", 22, "pod1", pilot_launch.time.time())
    assert any("LLAMA_RUN_MODE=full" in c and "259200" in c for c in calls)
    assert any("259830s" in c for c in calls)
    assert json.loads((staged / "launch.json").read_text())["mode"] == "full"


def test_70b_trial_launches_on_two_gpus_and_unapproved_modes_are_refused(staged, monkeypatch):
    report = json.loads((staged / "preflight.json").read_text())
    report.update(
        model="meta-llama/Llama-3.1-70B-Instruct",
        mode="trial",
        job_minutes=90,
        hardware="rtx_pro_6000_x2",
        hourly_usd=HARDWARE["rtx_pro_6000_x2"]["hourly_usd"],
        gpus=2,
        min_vram_gib=180,
        capped_estimate_usd=10.22,
        approved_usd=10.50,
    )
    (staged / "preflight.json").write_text(json.dumps(report))
    monkeypatch.setenv("HFTOKEN", "test-private-value")
    monkeypatch.setattr(pilot_launch.time, "sleep", lambda _: None)
    calls = []
    monkeypatch.setattr(pilot_launch.subprocess, "run", lambda cmd, **kw: calls.append(cmd[-1]))
    pilot_launch.launch(staged, "example.test", 22, "pod1", pilot_launch.time.time())
    assert any("LLAMA_RUN_MODE=trial" in c and "GPU_COUNT=2" in c for c in calls)

    report.update(mode="full", job_minutes=2520, capped_estimate_usd=229.5)
    (staged / "preflight.json").write_text(json.dumps(report))
    pilot_launch.launch(staged, "example.test", 22, "pod1", pilot_launch.time.time())
    assert any("LLAMA_RUN_MODE=full" in c and "151200" in c for c in calls)

    report.update(mode="pilot", job_minutes=540, capped_estimate_usd=50.0)
    (staged / "preflight.json").write_text(json.dumps(report))
    with pytest.raises(KeyError):
        pilot_launch.launch(staged, "example.test", 22, "pod1", pilot_launch.time.time())


def test_no_volume_launch_takes_an_hour_of_grace_and_counts_its_cost(staged, monkeypatch):
    report = json.loads((staged / "preflight.json").read_text())
    report.update(
        model="meta-llama/Llama-3.1-70B-Instruct",
        mode="full",
        job_minutes=2520,
        hardware="rtx_pro_6000_x2",
        hourly_usd=HARDWARE["rtx_pro_6000_x2"]["hourly_usd"],
        gpus=2,
        min_vram_gib=180,
        capped_estimate_usd=229.49,
        approved_usd=235.0,
    )
    (staged / "preflight.json").write_text(json.dumps(report))
    monkeypatch.setenv("HFTOKEN", "test-private-value")
    monkeypatch.setattr(pilot_launch.time, "sleep", lambda _: None)
    calls = []
    monkeypatch.setattr(pilot_launch.subprocess, "run", lambda cmd, **kw: calls.append(cmd[-1]))
    started = pilot_launch.time.time()
    record = pilot_launch.launch(
        staged, "example.test", 22, "pod1", started, persistent_volume=False
    )
    assert any("AUTOSTOP_GRACE_SECONDS=3600" in c for c in calls)
    assert any(f"{2520 * 60 + 3630}s" in c for c in calls)
    assert record["removal_by"] == started + 600 + 2520 * 60 + 3630

    report.update(capped_estimate_usd=231.0)  # within $235, but not with the extra $4.51
    (staged / "preflight.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="budget"):
        pilot_launch.launch(staged, "example.test", 22, "pod1", started, persistent_volume=False)


def test_pull_reports_done_only_when_checked_before_the_copy(tmp_path, monkeypatch):
    import io
    import tarfile

    connection = tmp_path / "run.json"
    connection.write_text(
        json.dumps(dict(host="example.test", port=22, output="/workspace/llama-pilot-pod1"))
    )
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        data = b"{}"
        info = tarfile.TarInfo("llama-pilot-pod1/full/progress.json")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    order = []

    def run(cmd, **kwargs):
        if cmd[0] == "ssh" and cmd[-1].startswith("test -e"):
            order.append("done-check")
            return SimpleNamespace(returncode=0)
        if cmd[0] == "ssh":
            order.append("copy")
            return SimpleNamespace(stdout=buffer.getvalue())
        return pilot_launch.subprocess.__dict__["_real_run"](cmd, **kwargs)

    monkeypatch.setattr(
        pilot_launch.subprocess, "_real_run", pilot_launch.subprocess.run, raising=False
    )
    monkeypatch.setattr(pilot_launch.subprocess, "run", run)
    assert pilot_launch.pull_run(connection, tmp_path / "copy") is True
    assert order == ["done-check", "copy"]
    assert (tmp_path / "copy/llama-pilot-pod1/full/progress.json").read_text() == "{}"


def test_extract_launch_seeds_generations_and_requires_a_seed(staged, tmp_path, monkeypatch):
    report = json.loads((staged / "preflight.json").read_text())
    report.update(mode="extract", job_minutes=720, capped_estimate_usd=33.58)
    (staged / "preflight.json").write_text(json.dumps(report))
    seed = tmp_path / "old-run"
    (seed / "full/generations").mkdir(parents=True)
    (seed / "full/records").mkdir()
    (seed / "full/generations/manifest.json").write_text("{}")
    monkeypatch.setenv("HFTOKEN", "test-private-value")
    monkeypatch.setattr(pilot_launch.time, "sleep", lambda _: None)
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(stdout=b"archive")

    monkeypatch.setattr(pilot_launch.subprocess, "run", run)
    pilot_launch.launch(
        staged, "example.test", 22, "pod1", pilot_launch.time.time(), seed_from=seed
    )
    copy = next(i for i, (cmd, _) in enumerate(calls) if "/full && tar -xz" in cmd[-1])
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(calls[copy][1]["input"]), mode="r:gz") as archive:
        assert "generations/manifest.json" in archive.getnames()
    start = next(i for i, (cmd, _) in enumerate(calls) if "LLAMA_RUN_MODE=extract" in cmd[-1])
    assert copy < start
    with pytest.raises(ValueError, match="seed_from"):
        pilot_launch.launch(staged, "example.test", 22, "pod1", pilot_launch.time.time())
