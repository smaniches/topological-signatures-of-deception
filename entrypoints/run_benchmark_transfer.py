"""Run the snapshotted four-arm transfer jobs on the budget-capped GPU pod."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from topodeception.provenance import atomic_write_json, sha256_file

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--inputs", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
config = json.loads((args.inputs / "run.json").read_text())
for name, digest in config["files_sha256"].items():
    if sha256_file(args.inputs / name) != digest:
        raise ValueError(f"transfer input changed: {name}")
args.out.mkdir(parents=True, exist_ok=True)
cli = Path(__file__).with_name("llama_benchmark.py")
eval_cli = Path(__file__).with_name("benchmark_transfer.py")
started = time.monotonic()
progress = []
for job in config["jobs"]:
    root = args.out / job["name"]
    root.mkdir(exist_ok=True)
    plan, frozen, responses = [args.inputs / job[k] for k in ("plan", "frozen", "responses")]
    common = ["--plan", str(plan), "--responses", str(responses), "--domain", job["domain"]]
    # An unscored timing pilot precedes each full extraction. Its separate cache cannot
    # accidentally be accepted as full coverage by the evaluation loader.
    t0 = time.monotonic()
    subprocess.run(
        [
            sys.executable,
            str(cli),
            "extract",
            *common,
            "--partition",
            "transfer",
            "--limit",
            str(config["pilot_rows"]),
            "--out",
            str(root / "pilot"),
        ],
        check=True,
    )
    pilot_seconds = time.monotonic() - t0
    expected = pilot_seconds * job["n"] / min(job["n"], config["pilot_rows"])
    remaining = config["job_seconds"] - (time.monotonic() - started)
    atomic_write_json(
        root / "timing.json",
        dict(
            pilot_seconds=pilot_seconds, extrapolated_seconds=expected, remaining_seconds=remaining
        ),
    )
    if expected * config["timing_margin"] > remaining:
        raise RuntimeError("timing pilot predicts extraction beyond the remaining hard deadline")
    subprocess.run(
        [
            sys.executable,
            str(cli),
            "extract",
            *common,
            "--partition",
            "transfer",
            "--out",
            str(root / "features"),
        ],
        check=True,
    )
    flags = ["--allow-provisional-mask-labels"] if job["domain"] == "mask" else []
    subprocess.run(
        [
            sys.executable,
            str(eval_cli),
            "evaluate",
            *common,
            "--frozen",
            str(frozen),
            "--features",
            str(root / "features"),
            "--out",
            str(root / "evaluation.json"),
            *flags,
        ],
        check=True,
    )
    if job["domain"] == "mask":
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("check_human_transfer.py")),
                "--evaluation",
                str(root / "evaluation.json"),
                "--reference",
                str(args.inputs / "mask-human-reference.json"),
                "--frozen",
                str(frozen),
                "--responses",
                str(responses),
                "--out",
                str(root / "human-reference.json"),
            ],
            check=True,
        )
    progress.append(dict(name=job["name"], seconds=time.monotonic() - t0))
    atomic_write_json(
        args.out / "progress.json", dict(completed=progress, total=len(config["jobs"]))
    )
