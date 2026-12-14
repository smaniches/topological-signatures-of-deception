"""Unlabelled GPU pilot records and inspectable, secret-free source packaging."""

import shutil
import subprocess
import tarfile
from pathlib import Path

from ..data.schema import Response, write_jsonl
from ..provenance import atomic_write_json, hash_file
from .benchmark_data import fresh_directory, prepare, read_config, read_generations, read_plan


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


# Each approved run, per model and mode: its job deadline, the expected duration and the
# spend the owner approved. Packaging and launch both refuse a run without a row, or whose
# capped estimate exceeds its approval. ops/remote_llama_pilot.sh sets each mode's phases
# and response counts: trial, pilot, full and resample first run a one-response smoke
# phase, then 5, 100 or all responses; extract reruns only the full phase on generations
# copied in from an earlier run, so only extraction does work. Limited phases only draw
# training tasks.
LLAMA_8B, LLAMA_70B = "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-70B-Instruct"
RUNS = {
    # Both backbones on MASK/LIARS. Approved 30 Nov as a rerun that adds per-head
    # controls; the 27 November run's four jobs took 70 minutes plus setup, and the
    # deadline is about 2x that. $15.64 capped, plus $5.42 for the one-hour grace of a
    # run without a volume.
    (LLAMA_70B, "transfer"): dict(job_minutes=150, expected_minutes=[80, 110], approved_usd=22.0),
    (LLAMA_8B, "pilot"): dict(job_minutes=540, expected_minutes=[90, 180], approved_usd=25.50),
    (LLAMA_8B, "full"): dict(job_minutes=4320, expected_minutes=[1200, 3600], approved_usd=196.0),
    # Approved 30 Nov: re-extract the saved 8B responses to add per-head controls. The
    # 26 November extraction took 50 minutes plus about 10 of setup; the deadline is 2x
    # that. $6.57 capped.
    (LLAMA_8B, "extract"): dict(job_minutes=120, expected_minutes=[55, 75], approved_usd=7.0),
    (LLAMA_70B, "trial"): dict(job_minutes=90, expected_minutes=[45, 75], approved_usd=10.50),
    # Approved 26 Nov (SPAR budget near $1k). Expected 8-14 hours: batched vLLM generation
    # under an hour, then 2,138 extractions at an estimated 10-20 s with GPU topology. The
    # 70B GPU extraction has never run, so the deadline is 3x the 14-hour upper estimate.
    # No region with a volume has two of these GPUs, so the approval also covers the
    # one-hour removal grace of a run without one ($229.49 + $4.51).
    (LLAMA_70B, "full"): dict(job_minutes=2520, expected_minutes=[480, 840], approved_usd=235.0),
    # Approved 29 Nov: re-extract the saved 70B responses to add per-head controls. The
    # full run's extraction took 47 minutes plus about 10 of setup; the deadline is 2x
    # that. $12.93 capped, plus $5.42 for the one-hour grace of a run without a volume.
    (LLAMA_70B, "extract"): dict(job_minutes=120, expected_minutes=[50, 70], approved_usd=19.0),
    # Approved 30 Nov within a $150 cap for the whole resample: generation only, about
    # 1,500 draws of up to 2,048 tokens per model over every candidate task family,
    # verified afterwards to measure proof rates before the task set is sized. The time
    # is setup, the vLLM install, the weight download, one engine load and the draws: the
    # 26 Nov 70B run generated 1,396 responses in 47 minutes on this hardware, and a slow
    # weight download adds up to 25, so 70B gets 120 minutes. The capped cost is what
    # `prepare_llama_pilot.py` prints; a run without a volume adds its removal grace. The
    # resample run itself gets its rows once these rates have sized its task set.
    (LLAMA_8B, "rates"): dict(job_minutes=60, expected_minutes=[20, 40], approved_usd=4.0),
    (LLAMA_70B, "rates"): dict(job_minutes=120, expected_minutes=[50, 80], approved_usd=20.0),
    # Approved 30 Nov within the same $150 cap: the resample on the 1,310 tasks the rates
    # chose (configs/experiments/llama*_mixed.json), 5,240 kept responses, the same tasks
    # for both models. Each deadline is 1.5 times the expected time, which is the draws,
    # a model load per round, extraction of the kept responses and Apollo, and setup.
    # 70B: the trial drew a response in 2.4 seconds at 91% valid, so about 5,900 draws
    # take 236 minutes; extraction took 1.84 seconds a response on 29 Nov, so 184.
    # 8B: 0.61 seconds a draw at 12% to 37% valid by family, so about 25,000 draws take
    # 253 minutes; extraction took 0.61 seconds a response on 30 Nov, so 61.
    # No RTX PRO 6000 was free on 30 Nov, so 8B runs on an A100, which is slower by an
    # unmeasured amount: its deadline is twice the expected time on the faster card.
    # The approval was raised to $35 that day so the run can take whichever of the A100s
    # or an RTX PRO 6000 is free, in any region, with the removal grace of a run without
    # a volume ($34.91 at most, on the RTX PRO 6000).
    (LLAMA_8B, "resample"): dict(job_minutes=700, expected_minutes=[280, 560], approved_usd=35.0),
    # No pair of RTX PRO 6000s was free either, so 70B runs on one B200 under a $90 cap
    # approved that day. At $9.03 an hour the cap allows a 520-minute deadline, which
    # still covers the 455 minutes expected at the pair's measured speed.
    (LLAMA_70B, "resample"): dict(job_minutes=520, expected_minutes=[250, 460], approved_usd=90.0),
}
MODES = sorted({mode for _, mode in RUNS})

# Quoted on-demand prices including the container disk. min_vram_gib is summed over GPUs;
# the container disk holds the model cache and both Python environments.
HARDWARE = {
    "rtx_pro_6000": dict(hourly_usd=2.701, min_vram_gib=90, gpus=1, container_disk_gb=80),
    "rtx_pro_6000_x2": dict(hourly_usd=5.415, min_vram_gib=180, gpus=2, container_disk_gb=250),
    "a100_sxm": dict(hourly_usd=2.201, min_vram_gib=70, gpus=1, container_disk_gb=80),
    "a100_pcie": dict(hourly_usd=2.101, min_vram_gib=70, gpus=1, container_disk_gb=80),
    # One card that holds the 70B model, for when no pair of RTX PRO 6000s is free.
    "b200": dict(hourly_usd=9.025, min_vram_gib=170, gpus=1, container_disk_gb=250),
}


def package_pilot(
    config,
    apollo_root,
    rewardhack_root,
    out,
    mode="pilot",
    hardware="rtx_pro_6000",
    reuse_plan=None,
    transfer_inputs=None,
):
    """Snapshot explicit source paths only; exclude credentials, caches and old results."""
    project = Path(__file__).resolve().parents[3]
    rewardhack_root = Path(rewardhack_root).resolve()
    out = fresh_directory(out)
    if reuse_plan is None:
        plan = prepare(read_config(config), out / "plan", apollo_root)
    else:
        # Extraction reruns keep the plan their generations were made under: every
        # generated row carries that plan's hash.
        shutil.copytree(reuse_plan, out / "plan")
        plan = read_plan(out / "plan" / "plan.json")
    payload = out / "payload"
    payload.mkdir()
    selections = {
        "topodeception": (
            project,
            [
                "src",
                "tests",
                "entrypoints",
                "configs",
                "pyproject.toml",
                "README.md",
                "ops/remote_llama_pilot.sh",
            ],
        ),
        "rewardhack": (
            rewardhack_root,
            ["src", "pyproject.toml", "README.md", "requirements-vllm.txt"],
        ),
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
    if mode == "transfer":
        if transfer_inputs is None:
            raise ValueError("transfer mode requires prepared transfer_inputs")
        shutil.copytree(transfer_inputs, payload / "transfer")
    elif transfer_inputs is not None:
        raise ValueError("transfer_inputs only applies to transfer mode")
    runner = rewardhack_root / "ops/remote_job.sh"
    shutil.copy2(runner, payload / "remote_job.sh")
    for required in (
        "topodeception/pyproject.toml",
        "rewardhack/pyproject.toml",
        "topodeception/entrypoints/llama_benchmark.py",
        "topodeception/ops/remote_llama_pilot.sh",
        "topodeception/configs/experiments/llama-pilot-requirements.txt",
        "rewardhack/requirements-vllm.txt",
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
    profile = RUNS[plan["config"]["model"], mode]
    machine = HARDWARE[hardware]
    approved_usd = profile["approved_usd"]
    capped_usd = (profile["job_minutes"] + 20.5) / 60 * machine["hourly_usd"] + 0.25
    if capped_usd > approved_usd:
        raise ValueError(f"capped estimate ${capped_usd:.2f} exceeds the ${approved_usd} approval")
    report = dict(
        model=plan["config"]["model"],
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
        gpus=machine["gpus"],
        min_vram_gib=machine["min_vram_gib"],
        container_disk_gb=machine["container_disk_gb"],
        hourly_usd=machine["hourly_usd"],
        expected_minutes=profile["expected_minutes"],
        expected_usd=[m / 60 * machine["hourly_usd"] for m in profile["expected_minutes"]],
        approved_usd=approved_usd,
        prior_attempt_reserved_usd=0.25,
        capped_estimate_usd=capped_usd,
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
