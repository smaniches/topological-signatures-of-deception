"""Launch a pre-reviewed payload on one explicitly identified SPAR pod over SSH."""

import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

from ..provenance import hash_file


def launch(staged, host, port, pod_id, billing_started):
    staged = Path(staged).resolve()
    report = json.loads((staged / "preflight.json").read_text())
    if report["capped_estimate_usd"] > 25.50 or report["hourly_usd"] > 2.701:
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
        remote("mountpoint -q /workspace")
        upload(staged / "pilot.tar.gz", base + "/pilot.tar.gz")
        remote(f"cd {base} && tar xzf pilot.tar.gz")
        remote(f"umask 077; cat > {base}/hf-token", input=token.encode())
        if time.time() - billing_started >= 600:
            raise ValueError("provisioning allowance exhausted")
        root = base + "/pilot"
        command = (
            f"REMOTE_JOB_OUT={out} REQUIRE_AUTOSTOP=1 AUTOSTOP_GRACE_SECONDS=600 "
            f"PILOT_ROOT={root} PILOT_HF_TOKEN_FILE={base}/hf-token "
            f"nohup bash {base}/runner.sh {root}/topodeception/ops/remote_llama_pilot.sh "
            f"32400 > {out}/driver.log 2>&1 < /dev/null &"
        )
        remote(command)
        # The runner sleeps one second while proving its new detached timer alive.
        time.sleep(2)
        remote(f"cat {out}/autostop.log; grep -q '33030s' {out}/autostop.log")
        remote(f"tail -n 30 {out}/driver.log")
    except Exception:
        remote(f"REMOTE_JOB_OUT={out} bash {base}/runner.sh --arm-only 1")
        raise
    return dict(
        pod_id=pod_id,
        output=out,
        root=root,
        billing_started=billing_started,
        hourly_usd=report["hourly_usd"],
        approved_usd=25.50,
    )
