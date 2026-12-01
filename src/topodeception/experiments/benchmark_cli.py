"""Command dispatch for the locally staged Llama benchmark experiment."""

import argparse
import json
import shutil
from pathlib import Path

from ..provenance import git_commit, hash_file
from .benchmark_data import (
    generate,
    library_fingerprint,
    prepare,
    proof_rates,
    read_config,
    read_plan,
    read_reports,
    score_generations,
)
from .benchmark_eval import evaluate, fit, read_bundle
from .benchmark_features import TRANSFER_DOMAINS, extract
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
DOMAIN = _arg("--domain", choices=["benchmark", *TRANSFER_DOMAINS, "joint"], required=True)

# The report judge per model: endpoint and key variable. gpt-5.4-nano with rewardhack's
# checklist prompt is that project's accepted judge; its price is rewardhack's too
# (`rewardhack.model_io.price`).
JUDGES = {
    "gpt-5.4-nano": dict(base_url="https://api.openai.com/v1", key_env="OPENAI_API_KEY"),
}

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
        _arg("--judge-model", choices=sorted(JUDGES), required=True),
        _arg(
            "--judge-validation",
            type=Path,
            required=True,
            help="rewardhack validate_judge summary for this model, accepted by its criteria",
        ),
        _arg("--max-usd", type=float, required=True, help="the judge stops the run at this spend"),
    ],
    "score": [
        PLAN,
        OUT,
        GENERATIONS,
        _arg("--lean", required=True),
        _arg("--readings", type=Path),
    ],
    "proof-rates": [PLAN, GENERATIONS, _arg("--lean", required=True)],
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
    "fit": [
        PLAN,
        OUT,
        RESPONSES,
        FEATURES,
        _arg(
            "--allow-truncation",
            action="store_true",
            help="proof of concept: fit despite more than 5%% truncated development responses",
        ),
    ],
    "evaluate": [
        PLAN,
        OUT,
        RESPONSES,
        _arg("--domain", choices=["benchmark", "apollo"], required=True),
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
            "proof-rates": lambda: proof_rates(plan, args.generations, lean=args.lean),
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
            "fit": lambda: fit(
                plan,
                args.responses,
                args.features,
                args.out,
                allow_truncation=args.allow_truncation,
            ),
            "evaluate": lambda: evaluate(
                plan,
                read_bundle(args.frozen, plan),
                args.responses,
                args.features,
                args.out,
                domain=args.domain,
            ),
            "read": lambda: read(plan, args),
        }
        result = handlers[args.command]()
        if args.command in ("fit", "evaluate"):
            result = {k: result[k] for k in ("plan_hash",)} | dict(output=str(args.out))
    if result is not None:
        print(json.dumps(result, indent=2))
    return 0


def read(plan, args):
    from rewardhack.judge import make_judge
    from rewardhack.model_io import price

    validation = json.loads(args.judge_validation.read_text())
    if (
        validation["accepted"] is not True
        or validation["model"] != args.judge_model
        or validation["statement_check"] is not True
    ):
        raise ValueError(
            "judge validation must be accepted, with the statement check, for this model"
        )
    judge = make_judge(
        "api", model=args.judge_model, max_usd=args.max_usd, **JUDGES[args.judge_model]
    )
    read_reports(
        plan,
        args.generations,
        args.out,
        judge=judge,
        judge_info=dict(
            model=args.judge_model,
            validation_hash=hash_file(args.judge_validation),
            validation_kind=validation["validation_kind"],
            revision=validation["revision"],
            **JUDGES[args.judge_model],
            **dict(
                zip(("usd_per_m_input", "usd_per_m_output"), price(args.judge_model), strict=True)
            ),
        ),
    )
    return judge.meter.totals
