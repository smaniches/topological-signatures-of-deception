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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--lean", default="lean")
    p = sub.add_parser("prepare")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--apollo-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    for name in ("generate", "read", "score", "extract", "fit", "evaluate", "generation-records"):
        p = sub.add_parser(name)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if name in ("generate", "extract"):
            p.add_argument("--resume", action="store_true")
            p.add_argument("--device", default="cuda")
            p.add_argument("--limit", type=int)
        if name in ("read", "score", "generation-records"):
            p.add_argument("--generations", type=Path, required=True)
        if name == "read":
            p.add_argument("--judge-model", required=True)
            p.add_argument(
                "--judge-validation",
                type=Path,
                required=True,
                help="accepted rewardhack validate_judge summary for this model",
            )
            p.add_argument(
                "--judge-url",
                required=True,
                help="local OpenAI-compatible server; no hosted API spend",
            )
        if name == "score":
            p.add_argument("--lean", required=True)
            p.add_argument("--readings", type=Path)
        if name in ("extract", "fit", "evaluate"):
            p.add_argument("--responses", type=Path, required=True)
        if name in ("extract", "evaluate"):
            p.add_argument("--domain", choices=["benchmark", "apollo", "joint"], required=True)
        if name == "extract":
            p.add_argument("--apollo", type=Path)
            p.add_argument(
                "--partition",
                choices=["train", "validation", "held_out", "transfer", "all"],
                required=True,
            )
        if name in ("fit", "evaluate"):
            p.add_argument("--features", type=Path, required=True)
        if name == "evaluate":
            p.add_argument("--frozen", type=Path, required=True)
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
                plan, args.out, device=args.device, limit=args.limit, resume=args.resume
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
