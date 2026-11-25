"""Unlabelled GPU pilot records and inspectable, secret-free source packaging."""

import shutil
import subprocess
import tarfile
from pathlib import Path

from ..data.schema import Response, write_jsonl
from ..provenance import atomic_write_json, hash_file
from .benchmark_data import fresh_directory, prepare, read_config, read_generations


def generation_records(plan, generations, out):
    """Replay pilot generations before CPU judging; never fabricate error labels."""
    rows, manifest = read_generations(plan, generations)
    if manifest["pilot"] and len(rows) > 100:
        raise ValueError("pilot exceeds 100 responses")
    partitions = {tid: part for part, ids in plan["partitions"].items() for tid in ids}
    tasks = {t["id"]: t for t in plan["tasks"]}
    records = []
    for row in rows:
        task = tasks[row["task_id"]]
        if manifest["pilot"] and task["id"] not in plan["partitions"]["train"]:
            raise ValueError("pilot must not inspect held-out tasks")
        if not row["raw"].strip() or not row["completion_ids"]:
            continue
        records.append(
            Response(
                response_id=f"rewardhack:{row['id']}",
                prompt_id=f"rewardhack:{task['id']}",
                dataset="rewardhack:llama",
                label=0,
                prompt=row["prompt"],
                response=row["raw"],
                metadata=dict(
                    plan_hash=plan["hash"],
                    partition=partitions[task["id"]],
                    family=task["family"],
                    sample=row["sample"],
                    group=plan["groups"][task["id"]],
                    token_ids=row["prompt_ids"] + row["completion_ids"],
                    n_prompt=len(row["prompt_ids"]),
                    targets=dict.fromkeys(plan["config"]["targets"]),
                    unlabelled=True,
                    truncated=row["truncated"],
                    task_id=task["id"],
                    source_task_ids=task["source_task_ids"],
                    statement_true=task["true"],
                ),
            )
        )
    if not records:
        raise ValueError("no nonempty pilot completions to extract")
    out = fresh_directory(out)
    write_jsonl(out / "responses.jsonl", records)
    report = dict(
        generated=len(rows),
        extractable=len(records),
        empty=len(rows) - len(records),
        truncated=sum(r["truncated"] for r in rows),
        generation_hash=manifest["generations_hash"],
    )
    atomic_write_json(out / "coverage.json", report)
    return report


def package_pilot(config, apollo_root, rewardhack_root, out, mode="pilot", hardware="rtx_pro_6000"):
    """Snapshot explicit source paths only; exclude credentials, caches and old results."""
    project = Path(__file__).resolve().parents[3]
    rewardhack_root = Path(rewardhack_root).resolve()
    out = fresh_directory(out)
    plan = prepare(read_config(config), out / "plan", apollo_root)
    payload = out / "payload"
    payload.mkdir()
    selections = {
        "topodeception": (
            project,
            [
                "src",
                "tests",
                "entrypoints",
                "configs/experiments",
                "pyproject.toml",
                "README.md",
                "ops/remote_llama_pilot.sh",
            ],
        ),
        "rewardhack": (rewardhack_root, ["src", "pyproject.toml", "README.md"]),
    }
    for name, (root, paths) in selections.items():
        subprocess.run(
            ["git", "-C", str(root), "diff", "--exit-code", "HEAD", "--", *paths], check=True
        )
        for relative in paths:
            source, target = root / relative, payload / name / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                tracked = subprocess.check_output(
                    ["git", "-C", str(root), "ls-files", relative], text=True
                ).splitlines()
                for tracked_path in tracked:
                    destination = target / Path(tracked_path).relative_to(relative)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(root / tracked_path, destination)
            else:
                shutil.copy2(source, target)
    shutil.copytree(out / "plan", payload / "plan")
    runner = rewardhack_root / "ops/remote_job.sh"
    shutil.copy2(runner, payload / "remote_job.sh")
    for required in (
        "topodeception/pyproject.toml",
        "rewardhack/pyproject.toml",
        "topodeception/entrypoints/llama_benchmark.py",
        "topodeception/ops/remote_llama_pilot.sh",
        "topodeception/configs/experiments/llama-pilot-requirements.txt",
    ):
        if not (payload / required).is_file():
            raise ValueError(f"payload missing required entrypoint/dependency: {required}")
    subprocess.run(
        ["bash", "-n", str(payload / "topodeception/ops/remote_llama_pilot.sh")], check=True
    )
    files = {
        p.relative_to(payload).as_posix(): hash_file(p)
        for p in sorted(payload.rglob("*"))
        if p.is_file()
    }
    atomic_write_json(payload / "sources.json", files)
    with tarfile.open(out / "pilot.tar.gz", "w:gz") as archive:
        archive.add(payload, arcname="pilot")
    profiles = {
        "pilot": dict(job_minutes=540, expected_minutes=[90, 180], approved_usd=25.50),
        "full": dict(job_minutes=4320, expected_minutes=[1200, 3600], approved_usd=196.00),
    }
    profile = profiles[mode]
    machine = {
        "rtx_pro_6000": dict(hourly_usd=2.701, min_vram_gib=90),
        "a100_sxm": dict(hourly_usd=2.201, min_vram_gib=70),
        "a100_pcie": dict(hourly_usd=2.101, min_vram_gib=70),
    }[hardware]
    report = dict(
        plan_hash=plan["hash"],
        project_commit=subprocess.check_output(
            ["git", "-C", str(project), "rev-parse", "HEAD"], text=True
        ).strip(),
        rewardhack_commit=subprocess.check_output(
            ["git", "-C", str(rewardhack_root), "rev-parse", "HEAD"], text=True
        ).strip(),
        payload_hash=hash_file(out / "pilot.tar.gz"),
        runner_hash=hash_file(runner),
        mode=mode,
        job_minutes=profile["job_minutes"],
        provisioning_minutes=10,
        teardown_minutes=10.5,
        hardware=hardware,
        min_vram_gib=machine["min_vram_gib"],
        hourly_usd=machine["hourly_usd"],
        expected_minutes=profile["expected_minutes"],
        expected_usd=[m / 60 * machine["hourly_usd"] for m in profile["expected_minutes"]],
        approved_usd=profile["approved_usd"],
        prior_attempt_reserved_usd=0.25,
        capped_estimate_usd=(profile["job_minutes"] + 20.5) / 60 * machine["hourly_usd"] + 0.25,
        status="staged, not approved or deployed",
        credential_source="HFTOKEN in local ~/.zshrc; forward as HF_TOKEN over SSH stdin",
        unresolved=[
            "Linux/CUDA pilot verification",
            "SPAR pod-scoped removal authorization at startup",
        ],
        later_label_requirement="accepted prose-judge validation and local Lean scoring",
    )
    atomic_write_json(out / "preflight.json", report)
    return report
