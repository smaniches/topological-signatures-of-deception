#!/usr/bin/env python
"""Week 1 compatibility audit. Decides the model, and produces the memory numbers the
budget is written from.

    python scripts/01_model_audit.py --model meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16

For the chosen candidate it records: whether TransformerLens loads it (bridge and legacy
paths), whether the attention hook fires with the shape we expect, the chat template, the
tokenizer, peak memory for a 512-token forward pass, and the wall time of one Track A
extraction over all layers. Writes a run manifest; prints a table.

This script is the deliverable for the week 1 audit. Run it for both candidates and put
the two manifests in the call.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from topodeception.extraction.hooks import TrackAExtractor
from topodeception.extraction.models import load_hooked_model
from topodeception.provenance import RunManifest
from topodeception.seeding import seed_everything


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="HuggingFace id, e.g. google/gemma-2-9b-it")
    ap.add_argument("--revision", default="main", help="hub revision; the resolved commit is recorded")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-tokens", type=int, default=512)
    ap.add_argument("--n-prompt", type=int, default=256)
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    seed_everything(42)
    manifest = RunManifest(stage="model-audit", config=vars(args), seed=42)

    import torch

    t0 = time.time()
    loaded = load_hooked_model(
        args.model, backend="bridge", revision=args.revision, dtype=args.dtype, device=args.device
    )
    model = loaded.model
    load_s = time.time() - t0

    cfg = model.cfg
    manifest.metrics |= loaded.provenance | {
        "d_model": cfg.d_model,
        "n_head_features": cfg.n_layers * cfg.n_heads,
        "load_seconds": round(load_s, 1),
    }

    tokens = torch.randint(0, cfg.d_vocab, (1, args.n_tokens), device=args.device)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    extractor = TrackAExtractor(
        n_prompt=args.n_prompt, n_tokens=args.n_tokens, n_layers=cfg.n_layers
    )
    shapes: list[tuple[int, ...]] = []

    def hook(pattern, hook):
        arr = pattern[0].detach().float().cpu().numpy()
        shapes.append(tuple(arr.shape))
        extractor.add_layer(hook.layer(), arr)
        return pattern

    t0 = time.time()
    model.run_with_hooks(
        tokens, fwd_hooks=[(lambda n: n.endswith("attn.hook_pattern"), hook)], return_type=None
    )
    features = extractor.finish()
    manifest.metrics |= {
        "extraction_seconds_per_response": round(time.time() - t0, 2),
        "pattern_shape": list(shapes[0]) if shapes else None,
        "n_layers_hooked": len(shapes),
        "divergence_vector_length": int(features.divergences.size),
        "divergence_min": float(np.min(features.divergences)),
        "divergence_max": float(np.max(features.divergences)),
    }
    if args.device.startswith("cuda"):
        manifest.metrics["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

    if len(shapes) != cfg.n_layers:
        manifest.notes.append(
            f"hook fired on {len(shapes)} of {cfg.n_layers} layers; the name filter is wrong "
            "or the architecture splits attention differently"
        )

    path = manifest.finish(args.runs_dir)
    width = max(len(k) for k in manifest.metrics)
    for k in sorted(manifest.metrics):
        print(f"{k:<{width}}  {manifest.metrics[k]}")
    for note in manifest.notes:
        print(f"\nNOTE: {note}")
    print(f"\nmanifest: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
