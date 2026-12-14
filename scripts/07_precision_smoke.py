#!/usr/bin/env python
"""Compare fp32 and bf16 Track A on one real TRAINING response, sequentially.

Reports numerical differences; it does not define a scientific acceptance threshold.
Models are released between runs. No full attention patterns are saved.
"""

from __future__ import annotations

import argparse
import gc
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from topodeception.data.schema import load_jsonl
from topodeception.extraction.hooks import TrackAExtractor
from topodeception.extraction.models import load_hooked_model
from topodeception.provenance import RunManifest
from topodeception.seeding import seed_everything
from topodeception.splits import Split
from topodeception.tokenization import tokenize_target_chat_response


def measure(model_name, revision, response, dtype, policy):
    import torch

    seed_everything(42)
    loaded = load_hooked_model(
        model_name, backend="bridge", revision=revision, dtype=dtype, device="cuda"
    )
    model = loaded.model
    ids, n_prompt = tokenize_target_chat_response(
        model.tokenizer,
        response.metadata["input_messages"],
        response.response,
        policy=policy,
    )
    tokens = torch.tensor([ids], device="cuda")
    extractor = TrackAExtractor(n_prompt=n_prompt, n_tokens=tokens.shape[1])

    def hook(pattern, hook):
        extractor.add_layer(hook.layer(), pattern[0].detach().float().cpu().numpy())
        return pattern

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        model.run_with_hooks(
            tokens,
            fwd_hooks=[(lambda n: n.endswith("attn.hook_pattern"), hook)],
            return_type=None,
        )
    features = extractor.finish()
    if len(features.layers) != model.cfg.n_layers:
        raise ValueError("attention hooks did not cover every layer")
    result = {
        "provenance": loaded.provenance,
        "seconds": time.perf_counter() - started,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "n_layers_hooked": len(features.layers),
        "n_tokens": features.n_tokens,
        "n_prompt": n_prompt,
        "n_features": len(features.divergences),
    }
    vector = features.divergences / features.n_response
    token_ids = tokens[0].tolist()
    del model, loaded, tokens
    gc.collect()
    torch.cuda.empty_cache()
    return vector, token_ids, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument(
        "--boundary-policy", choices=["strict", "separate", "space"], default="strict"
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("use an immutable model revision")
    split = Split.from_json(args.split)
    records = list(load_jsonl(args.responses))
    response = next(r for r in records if r.prompt_id in split.train)
    manifest = RunManifest(stage="precision-smoke", config=vars(args), seed=42)
    manifest.split_hash = split.hash
    manifest.add_input("responses", args.responses)
    manifest.add_input("split", args.split)
    fp32, ids32, metrics32 = measure(
        args.model, args.revision, response, "float32", args.boundary_policy
    )
    bf16, ids16, metrics16 = measure(
        args.model, args.revision, response, "bfloat16", args.boundary_policy
    )
    if ids32 != ids16:
        raise ValueError("fp32 and bf16 did not use identical tokens")
    difference = np.abs(fp32 - bf16)
    manifest.metrics = {
        "fp32": metrics32,
        "bf16": metrics16,
        "response_id": response.response_id,
        "normalized_divergence_abs_difference_max": float(difference.max()),
        "normalized_divergence_abs_difference_mean": float(difference.mean()),
        "identical_tokens": True,
    }
    manifest.notes.append(
        "One training response; no held-out scoring or scientific acceptance claim."
    )
    print(manifest.metrics)
    print(f"manifest: {manifest.finish(args.runs_dir)}")


if __name__ == "__main__":
    main()
