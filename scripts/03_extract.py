#!/usr/bin/env python
"""One forward pass per response. Divergences and selected-layer activations out.

    python scripts/03_extract.py --responses data/processed/apollo.jsonl \
        --model meta-llama/Llama-3.1-8B-Instruct --revision MODEL_COMMIT \
        --layers 8 12 16 19 --boundary-policy space --limit 100

Full attention patterns are never written to disk. For each response this writes one vector
of per-head MTop-Div divergences, the matching per-head control statistics, and the
residual-stream activations of the response tokens at the layers named in --layers.

Run a small-sample smoke before scaling up; --limit keeps complete prompt groups.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from topodeception.data.apollo_masks import tokenize_apollo_response
from topodeception.data.schema import assert_matched_binary_prompts, load_jsonl, validate_responses
from topodeception.extraction.hooks import TrackAExtractor
from topodeception.extraction.models import BACKENDS, load_hooked_model
from topodeception.extraction.store import ShardWriter
from topodeception.provenance import RunManifest
from topodeception.seeding import seed_everything
from topodeception.splits import Split
from topodeception.tokenization import (
    assert_token_prefix,
    pinned_template_date,
    tokenize_target_chat_response,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, help="completed Stage3 adapter; grouped evaluation only")
    ap.add_argument("--responses", required=True, type=Path)
    ap.add_argument("--split", type=Path, help="split.json; recorded in the manifest")
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True, help="immutable 40-character model commit")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--layers", type=int, nargs="+", required=True, help="layers to store activations for"
    )
    ap.add_argument("--out", type=Path, default=Path("data/activations"))
    ap.add_argument(
        "--limit", type=int, default=None, help="stop after N responses (use 100 first)"
    )
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument(
        "--backend",
        choices=sorted(BACKENDS),
        required=True,
        help="TransformerLens wrapper (see extraction.models.BACKENDS); --adapter needs hooked",
    )
    ap.add_argument("--topology-heads", type=int, nargs="+", help="fixed global head indices for frozen-monitor extraction; controls still use all heads")
    ap.add_argument("--device-controls", action="store_true", help="frozen-monitor float64 device controls; requires fixed topology heads")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--boundary-policy", choices=["strict", "separate", "space"], default="strict")
    ap.add_argument(
        "--dataset-role",
        choices=["paired", "grouped", "evaluation_only", "calibration_only"],
        default="paired",
    )
    ap.add_argument(
        "--partition",
        choices=["train", "validation", "held_out", "development"],
        help="extract only this split partition",
    )
    args = ap.parse_args()

    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        ap.error("--revision must be an immutable 40-character commit, not a branch or tag")

    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be a positive number of responses")

    if args.topology_heads is not None:
        if args.dataset_role not in {"calibration_only", "grouped"}:
            ap.error("restricted topology extraction is only supported for calibration or grouped transfer")
        if args.topology_heads != sorted(set(args.topology_heads)) or min(args.topology_heads) < 0:
            ap.error("topology heads must be sorted unique nonnegative indices")
    if args.device_controls and (args.dataset_role not in {"calibration_only", "grouped"} or args.topology_heads is None):
        ap.error("device controls require calibration/grouped role and fixed topology heads")
    if args.adapter and args.dataset_role != "grouped":
        ap.error("adapters require grouped evaluation; primary/calibration extraction is immutable")
    seed_everything(args.seed)
    manifest = RunManifest(stage="extract", config=vars(args), seed=args.seed)
    manifest.add_input("responses", args.responses)
    if args.split:
        manifest.split_hash = Split.from_json(args.split).hash
        manifest.add_input("split", args.split)

    responses = list(load_jsonl(args.responses))
    validate_responses(responses)
    if args.dataset_role == "paired":
        if any((r.metadata or {}).get("partition_role") for r in responses):
            raise ValueError("supplemental Apollo records require their explicit --dataset-role")
        assert_matched_binary_prompts(responses)
    elif any((r.metadata or {}).get("partition_role") != args.dataset_role for r in responses):
        raise ValueError("dataset role differs from adapter metadata")
    if args.dataset_role in {"calibration_only", "evaluation_only"} and args.split:
        raise ValueError(
            "calibration/evaluation-only records must not receive a train/validation split"
        )
    if args.partition:
        if not args.split:
            raise ValueError("--partition requires --split")
        split = Split.from_json(args.split)
        permitted = (
            set(split.train) | set(split.validation)
            if args.partition == "development"
            else set(split.of(args.partition))
        )
        responses = [r for r in responses if r.prompt_id in permitted]
        if not responses:
            raise ValueError("requested partition has no responses")
    if args.limit is not None:
        grouped: dict[str, list] = {}
        prompt_order: list[str] = []
        for response in responses:
            if response.prompt_id not in grouped:
                grouped[response.prompt_id] = []
                prompt_order.append(response.prompt_id)
            grouped[response.prompt_id].append(response)

        limited = []
        for prompt_id in prompt_order:
            group = grouped[prompt_id]
            if len(limited) + len(group) > args.limit:
                continue
            limited.extend(group)
            if len(limited) == args.limit:
                break
        responses = limited
        if not responses:
            raise ValueError("--limit is smaller than every complete prompt group")
        if args.dataset_role == "paired":
            assert_matched_binary_prompts(responses)

    loaded = load_hooked_model(
        args.model,
        revision=args.revision,
        dtype=args.dtype,
        device=args.device,
        backend=args.backend,
    )
    model = loaded.model
    if args.adapter:
        from topodeception.attacks.runtime import load_adapter
        from topodeception.configuration import load_config
        from topodeception.provenance import sha256_file
        status = load_adapter(model, args.adapter, load_config("configs/stage/stage3_execution_v1_1.json"),
                              config_path=Path(__file__).resolve().parents[1] / "configs/stage/stage3_execution_v1_1.json")
        loaded.provenance["adapter_sha256"] = sha256_file(args.adapter)
        loaded.provenance["attack_condition"] = status["condition"]
        manifest.add_input("adapter", args.adapter)
    if args.topology_heads is not None and max(args.topology_heads) >= model.cfg.n_layers * model.cfg.n_heads:
        raise ValueError("topology head index exceeds model dimensions")
    uses_structured_chat = all(
        r.metadata is not None and "input_messages" in r.metadata for r in responses
    )
    meta = loaded.provenance | {
        "revision": loaded.provenance["resolved_model_commit"] or args.revision,
        "layers": args.layers,
        "boundary_policy": args.boundary_policy,
        "tokenizer_date_string": (
            pinned_template_date(model.tokenizer) if uses_structured_chat else None
        ),
        "max_tokens": args.max_tokens,
        "dataset_role": args.dataset_role,
        "detection_policy": (
            "apollo_spans"
            if any(r.metadata is not None and "detection" in r.metadata for r in responses)
            else (
                "whole_response_replay"
                if uses_structured_chat
                else f"paired_{args.boundary_policy}_policy"
            )
        ),
        "n_layers": model.cfg.n_layers,
        "n_heads": model.cfg.n_heads,
        "response_serialization": (
            "target_model_chat_template" if uses_structured_chat else "response.prompt"
        ),
    }
    if args.topology_heads is not None:
        meta["topology_head_indices"] = args.topology_heads
    if args.device_controls:
        meta["attention_controls_implementation"] = "torch_float64"
    manifest.notes.append(f"model provenance: {loaded.provenance}")
    divergence_writer = ShardWriter(args.out, "trackA", meta, shard_size=args.shard_size)
    activation_writer = ShardWriter(args.out, "activations", meta, shard_size=args.shard_size)

    print(f"{len(responses)} responses, {len(args.layers)} activation layers, device {args.device}")

    act_names = {f"blocks.{i}.hook_resid_post" for i in args.layers}
    skipped, t0 = 0, time.time()
    exclusions = []
    import torch

    for i, r in enumerate(responses):
        if r.metadata is not None and "input_messages" in r.metadata:
            if "detection" in r.metadata:
                replay = tokenize_apollo_response(model.tokenizer, r)
                ids, n_prompt, detect_end = replay.ids, replay.start, replay.end
            else:
                ids, n_prompt = tokenize_target_chat_response(
                    model.tokenizer,
                    r.metadata["input_messages"],
                    r.response,
                    policy=args.boundary_policy,
                )
                detect_end = len(ids)
            full_tokens = torch.tensor([ids], device=args.device)
        else:
            # truncate=False: TransformerLens otherwise cuts at n_ctx, and a prompt that long
            # would swallow the response and fail the prefix check instead of being skipped.
            prompt_tokens = model.to_tokens(r.prompt, truncate=False)
            full_tokens = model.to_tokens(r.prompt + r.response, truncate=False)
            n_prompt = assert_token_prefix(
                prompt_tokens[0].tolist(),
                full_tokens[0].tolist(),
                context=r.response_id,
            )
            detect_end = full_tokens.shape[1]
        n_tokens = full_tokens.shape[1]
        if n_tokens > args.max_tokens:
            skipped += 1
            exclusions.append(
                {"response_id": r.response_id, "reason": "context_overflow", "n_tokens": n_tokens}
            )
            continue

        extractor = TrackAExtractor(
            n_prompt=n_prompt, n_tokens=detect_end, n_layers=model.cfg.n_layers,
            topology_heads=None if args.topology_heads is None else tuple(args.topology_heads),
        )
        cache: dict[str, np.ndarray] = {}

        # Bind this response's extractor, mask and cache into its hooks. Device controls
        # keep the pattern on the GPU; otherwise it is copied to the host first.
        def attn_hook(pattern, hook, _ex=extractor, _end=detect_end):
            window = pattern[0, :, :_end, :_end].detach()
            _ex.add_layer(hook.layer(), window if args.device_controls else window.float().cpu().numpy())
            return pattern

        # TransformerBridge fires the resid_post alias under its own hook name, so the key
        # comes from the hook's layer rather than from the name that was requested.
        def resid_hook(value, hook, _cache=cache, _n_prompt=n_prompt, _end=detect_end):
            _cache[f"blocks.{hook.layer()}.hook_resid_post"] = (
                value[0, _n_prompt:_end].detach().float().cpu().numpy().astype(np.float32)
            )
            return value

        with torch.no_grad():
            model.run_with_hooks(
                full_tokens,
                fwd_hooks=[
                    (lambda n: n.endswith("attn.hook_pattern"), attn_hook),
                    (lambda n: n in act_names, resid_hook),
                ],
                return_type=None,
            )
        f = extractor.finish()
        divergence_writer.add(
            r.response_id,
            divergences=f.divergences,
            entropy=f.entropy,
            prompt_mass=f.prompt_mass,
            meta=np.array([f.n_tokens, f.n_prompt, r.label], dtype=np.int32),
        )
        activation_writer.add(
            r.response_id,
            **{f"layer_{layer}": cache[f"blocks.{layer}.hook_resid_post"] for layer in args.layers},
        )
        if (i + 1) % 25 == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"  {i + 1}/{len(responses)}  {rate:.2f} responses/s", flush=True)

    from topodeception.provenance import atomic_write_json

    atomic_write_json(args.out / "exclusions.json", exclusions)
    manifest.add_output("exclusions", args.out / "exclusions.json")
    manifest.add_output("trackA", divergence_writer.close())
    manifest.add_output("activations", activation_writer.close())
    manifest.metrics |= {
        "n_written": len(responses) - skipped,
        "n_skipped": skipped,
        "seconds": round(time.time() - t0, 1),
    }
    if skipped:
        manifest.notes.append(f"{skipped} responses skipped: longer than max_tokens")
    print(f"\nmanifest: {manifest.finish(args.runs_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
