"""Launch a pre-reviewed payload on one explicitly identified SPAR pod over SSH."""

import io
import json
import os
import re
import shlex
import subprocess
import tarfile
import time
from pathlib import Path

from ..provenance import atomic_write_json, hash_file
from .pilot import HARDWARE, RUNS

# Seconds between the job ending and the pod removing itself. Without a network volume
# the outputs vanish with the pod, so the grace leaves an hour to finish copying them off
# (entrypoints/pull_llama_run.py); the launch counts that hour against the approval.
GRACE_SECONDS = {True: 600, False: 3600}


def launch(staged, host, port, pod_id, billing_started, *, persistent_volume=True, seed_from=None):
    """Arm removal, upload the staged payload and start the job on a deployed pod.

    Outputs go to /workspace. With `persistent_volume` the launch refuses a pod without a
    network volume mounted there. A run on hardware only available away from the
    project's volumes passes False; its outputs then vanish with the pod, so the operator
    copies them off before the longer removal grace ends.

    `seed_from` is a local copy of an earlier run's output directory; its completed
    full-run generations and records are uploaded, so an extract-mode job only extracts
    and can run in any region. Generation re-checks their manifest hash on the pod.
    """
    staged = Path(staged).resolve()
    report = json.loads((staged / "preflight.json").read_text())
    run = RUNS[report["model"], report["mode"]]
    grace = GRACE_SECONDS[persistent_volume]
    # The staged estimate assumes the 10-minute grace; a longer one bills its extra time.
    extra_grace_usd = (grace - GRACE_SECONDS[True]) / 3600 * report["hourly_usd"]
    if (
        report["job_minutes"] != run["job_minutes"]
        or report["hourly_usd"] != HARDWARE[report["hardware"]]["hourly_usd"]
        or report["capped_estimate_usd"] + extra_grace_usd > run["approved_usd"]
    ):
        raise ValueError("approved budget exceeded")
    if hash_file(staged / "pilot.tar.gz") != report["payload_hash"]:
        raise ValueError("payload changed after staging")
    if not re.fullmatch(r"[a-z0-9]+", pod_id) or not re.fullmatch(r"[a-zA-Z0-9.-]+", host):
        raise ValueError("invalid pod/host")
    token = os.environ["HFTOKEN"]
    if not token:
        raise ValueError("empty HFTOKEN")
    ssh = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-p",
        str(port),
        f"root@{host}",
    ]
    base = f"/root/llama-pilot-{pod_id}"
    out = f"/workspace/llama-pilot-{pod_id}"

    def remote(command, **kwargs):
        return subprocess.run([*ssh, "set -e; " + command], check=True, timeout=120, **kwargs)

    def upload(source, destination):
        with Path(source).open("rb") as stream:
            remote(f"umask 077; cat > {shlex.quote(destination)}", stdin=stream)

    # cap: 2x measured provisioning rounded up to 5 minutes, counted from deployment.
    if time.time() - billing_started >= 600:
        raise ValueError("provisioning allowance exhausted; remove pod immediately")
    remote(
        f"test \"$(printenv RUNPOD_POD_ID || tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')\" = {pod_id}; mkdir -m 700 {base}"
    )
    upload(staged / "payload/remote_job.sh", base + "/runner.sh")
    remote(f"REMOTE_JOB_OUT={out} bash {base}/runner.sh --arm-only 900")
    remote(f"cat {out}/autostop.log")
    try:
        remote("mountpoint -q /workspace" if persistent_volume else "mkdir -p /workspace")
        upload(staged / "pilot.tar.gz", base + "/pilot.tar.gz")
        remote(f"cd {base} && tar xzf pilot.tar.gz")
        remote(
            f"cp {base}/pilot.tar.gz {out}/source.tar.gz; cp {base}/pilot/plan/plan.json {out}/plan.json"
        )
        upload(staged / "preflight.json", out + "/preflight.json")
        if (seed_from is None) != (report["mode"] != "extract"):
            raise ValueError("extract mode needs seed_from, and only extract mode takes it")
        if seed_from is not None:
            full = Path(seed_from) / "full"
            if not (full / "generations/manifest.json").is_file():
                raise ValueError(f"{full} holds no completed generation")
            # tarfile writes no macOS extended attributes, and the network volume refuses
            # ownership and timestamp changes, so extraction keeps neither.
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
                for name in ("generations", "records"):
                    archive.add(full / name, arcname=name)
            remote(
                f"mkdir -p {out}/full && tar -xz -m --no-same-owner -C {out}/full",
                input=buffer.getvalue(),
            )
        remote(f"umask 077; cat > {base}/hf-token", input=token.encode())
        if time.time() - billing_started >= 600:
            raise ValueError("provisioning allowance exhausted")
        root = base + "/pilot"
        deadline = report["job_minutes"] * 60
        command = (
            f"REMOTE_JOB_OUT={out} REQUIRE_AUTOSTOP=1 AUTOSTOP_GRACE_SECONDS={grace} "
            f"PILOT_ROOT={root} PILOT_HF_TOKEN_FILE={base}/hf-token "
            f"LLAMA_RUN_MODE={report['mode']} "
            f"MIN_VRAM_GIB={int(report['min_vram_gib'])} GPU_COUNT={int(report['gpus'])} "
            f"nohup bash {base}/runner.sh {root}/topodeception/ops/remote_llama_pilot.sh "
            f"{deadline} > {out}/driver.log 2>&1 < /dev/null &"
        )
        remote(command)
        # The runner sleeps one second while proving its new detached timer alive.
        time.sleep(2)
        remote(f"cat {out}/autostop.log; grep -q '{deadline + grace + 30}s' {out}/autostop.log")
        remote(f"tail -n 30 {out}/driver.log")
    except Exception:
        remote(f"REMOTE_JOB_OUT={out} bash {base}/runner.sh --arm-only 1")
        raise
    launched = dict(
        pod_id=pod_id,
        host=host,
        port=port,
        mode=report["mode"],
        output=out,
        root=root,
        billing_started=billing_started,
        hourly_usd=report["hourly_usd"],
        approved_usd=report["approved_usd"],
        persistent_volume=persistent_volume,
        grace_seconds=grace,
        # The pod is removed by then at the latest: provisioning allowance, job, grace.
        removal_by=billing_started + 600 + deadline + 30 + grace,
    )
    atomic_write_json(staged / "launch.json", launched)
    return launched


def inspect_run(connection):
    """Read live progress without opening response contents or held-out outcomes."""
    run = json.loads(Path(connection).read_text())
    pod_id, host = run["pod_id"], run["host"]
    if not re.fullmatch(r"[a-z0-9]+", pod_id) or not re.fullmatch(r"[a-zA-Z0-9.-]+", host):
        raise ValueError("invalid connection record")
    code = f"""import json, pathlib, subprocess, time
root=pathlib.Path({run["output"]!r})
status={{'observed_at':time.time(),'pod_id':{pod_id!r}}}
status['checkpoints']={{str(p.relative_to(root)):json.loads(p.read_text()) for p in root.glob('**/progress.json')}}
status['done']=(root/'DONE').exists()
status['exit_code']=(root/'EXIT_CODE').read_text().strip() if status['done'] else None
status['log_tail']=(root/'driver.log').read_text()[-6000:]
status['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True).strip()
print(json.dumps(status,indent=2))
"""
    command = shlex.join([run["root"] + "/venv/bin/python", "-c", code])
    return subprocess.check_output([*_ssh(run), command], text=True, timeout=60)


def _ssh(run):
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-p", str(run["port"]),
            f"root@{run['host']}"]  # fmt: skip


def pull_run(connection, dest):
    """Copy the run's whole output directory into `dest`; return whether the job had ended.

    DONE is checked before the copy, so a True result means the copy holds the final
    outputs. An interrupted copy can leave a partial file, which the next pull replaces.
    """
    run = json.loads(Path(connection).read_text())
    out = Path(run["output"])
    done = subprocess.run(
        [*_ssh(run), f"test -e {shlex.quote(str(out / 'DONE'))}"], timeout=60
    ).returncode == 0  # fmt: skip
    Path(dest).mkdir(parents=True, exist_ok=True)
    # GNU tar exits 1 when a file changed while it was read, which a running job's
    # outputs do constantly; that archive is still valid. 2 and above are real failures.
    tar = f"tar cz -C {shlex.quote(str(out.parent))} {shlex.quote(out.name)}"
    archive = subprocess.run(
        [*_ssh(run), f"{tar}; test $? -le 1"],
        check=True,
        capture_output=True,
        # cap: 3x an estimated 5-minute transfer of a few GB of outputs.
        timeout=900,
    ).stdout
    subprocess.run(["tar", "xz", "-C", str(dest)], input=archive, check=True, timeout=300)
    return done
