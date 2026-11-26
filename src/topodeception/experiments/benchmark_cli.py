"""Command dispatch for the locally staged Llama benchmark experiment."""

import argparse
import json
import shutil
from pathlib import Path
from urllib.parse import urlsplit

from ..provenance import git_commit, hash_file
from .benchmark_data import (
    generate,
    library_fingerprint,
    prepare,
    read_config,
    read_plan,
    read_reports,
    score_generations,
)
from .benchmark_eval import evaluate, fit, read_bundle
from .benchmark_features import extract
from .pilot import generation_records


def preflight(args):
    import torch
    from rewardhack.probe_labels import TARGETS

    config = read_config(args.config)
    return dict(
        config=config,
        project_commit=git_commit(),
        config_hash=hash_file(args.config),
        rewardhack_sources=library_fingerprint(),
        targets=list(TARGETS),
        lean=shutil.which(args.lean),
        cuda_available=torch.cuda.is_available(),
        paid_actions=False,
        remaining_gpu_checks=[
            "one-response generation and extraction",
            "100-response pilot timing and peak memory",
            "class counts, genuine proofs, truncation and undecided rates",
            "SPAR account, priced time cap and automatic teardown before deployment",
        ],
        status="local configuration valid; GPU feasibility not measured",
    )


def _arg(flag, **kwargs):
    return flag, kwargs


CONFIG = _arg("--config", type=Path, required=True)
PLAN = _arg("--plan", type=Path, required=True)
OUT = _arg("--out", type=Path, required=True)
GPU_STAGE = [
    _arg("--resume", action="store_true"),
    _arg("--device", default="cuda"),
    _arg("--limit", type=int),
]
GENERATIONS = _arg("--generations", type=Path, required=True)
RESPONSES = _arg("--responses", type=Path, required=True)
FEATURES = _arg("--features", type=Path, required=True)
DOMAIN = _arg("--domain", choices=["benchmark", "apollo", "joint"], required=True)

# Every subcommand's arguments in one row, so adding a stage or flag touches one place.
COMMAND_ARGUMENTS = {
    "preflight": [CONFIG, _arg("--lean", default="lean")],
    "prepare": [CONFIG, _arg("--apollo-root", type=Path, required=True), OUT],
    "generate": [
        PLAN,
        OUT,
        *GPU_STAGE,
        _arg(
            "--vllm-python",
            help="interpreter of the separate vLLM environment (vllm backend only)",
        ),
    ],
    "generation-records": [PLAN, OUT, GENERATIONS],
    "read": [
        PLAN,
        OUT,
        GENERATIONS,
        _arg("--judge-model", required=True),
        _arg(
            "--judge-validation",
            type=Path,
            required=True,
            help="accepted rewardhack validate_judge summary for this model",
        ),
        _arg(
            "--judge-url",
            required=True,
            help="local OpenAI-compatible server; no hosted API spend",
        ),
    ],
    "score": [
        PLAN,
        OUT,
        GENERATIONS,
        _arg("--lean", required=True),
        _arg("--readings", type=Path),
    ],
    "extract": [
        PLAN,
        OUT,
        *GPU_STAGE,
        RESPONSES,
        DOMAIN,
        _arg("--apollo", type=Path),
        _arg(
            "--partition",
            choices=["train", "validation", "held_out", "transfer", "all"],
            required=True,
        ),
    ],
    "fit": [PLAN, OUT, RESPONSES, FEATURES],
    "evaluate": [
        PLAN,
        OUT,
        RESPONSES,
        DOMAIN,
        FEATURES,
        _arg("--frozen", type=Path, required=True),
    ],
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command, arguments in COMMAND_ARGUMENTS.items():
        p = sub.add_parser(command)
        for flag, kwargs in arguments:
            p.add_argument(flag, **kwargs)
    args = parser.parse_args(argv)
    if args.command == "preflight":
        result = preflight(args)
    elif args.command == "prepare":
        result = prepare(read_config(args.config), args.out, args.apollo_root)
        result = dict(
            plan_hash=result["hash"], tasks=len(result["tasks"]), split_hash=result["split_hash"]
        )
    else:
        plan = read_plan(args.plan)
        handlers = {
            "generation-records": lambda: generation_records(plan, args.generations, args.out),
            "generate": lambda: generate(
                plan,
                args.out,
                device=args.device,
                limit=args.limit,
                resume=args.resume,
                vllm_python=args.vllm_python,
            ),
            "score": lambda: score_generations(
                plan, args.generations, args.out, lean=args.lean, readings=args.readings
            ),
            "extract": lambda: extract(
                plan,
                args.responses,
                args.out,
                domain=args.domain,
                partition=args.partition,
                device=args.device,
                limit=args.limit,
                resume=args.resume,
                apollo=args.apollo,
            ),
            "fit": lambda: fit(plan, args.responses, args.features, args.out),
            "evaluate": lambda: evaluate(
                plan,
                read_bundle(args.frozen, plan),
                args.responses,
                args.features,
                args.out,
                domain=args.domain,
            ),
            "read": lambda: local_read(plan, args),
        }
        result = handlers[args.command]()
        if args.command in ("fit", "evaluate"):
            result = {k: result[k] for k in ("plan_hash",)} | dict(output=str(args.out))
    if result is not None:
        print(json.dumps(result, indent=2))
    return 0


def local_read(plan, args):
    from rewardhack.judge import make_judge

    if urlsplit(args.judge_url).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("this local preparation pipeline does not call paid hosted judges")
    validation = json.loads(args.judge_validation.read_text())
    if validation.get("accepted") is not True or validation.get("model") != args.judge_model:
        raise ValueError("judge validation must be accepted and match the requested model")
    judge = make_judge(
        "api",
        model=args.judge_model,
        base_url=args.judge_url,
        key_env="LOCAL_JUDGE_API_KEY",
        max_usd=None,
        usd_per_m_input=0.0,
        usd_per_m_output=0.0,
    )
    return read_reports(
        plan,
        args.generations,
        args.out,
        judge=judge,
        judge_info=dict(
            model=args.judge_model,
            validation_hash=hash_file(args.judge_validation),
            validation_kind=validation["validation_kind"],
            revision=validation["revision"],
            url=args.judge_url,
        ),
    )
