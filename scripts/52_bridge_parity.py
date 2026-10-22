#!/usr/bin/env python
"""Validation-only pinned Llama legacy/Bridge comparison; never changes the loader.

Legacy and bridge weights are loaded sequentially, not simultaneously. Compare
raw and compatibility Bridge paths and retain the original Track A smoke bound.
"""
import argparse
import gc
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.data.apollo_masks import MaskedReplay, tokenize_apollo_response
from topodeception.data.schema import load_jsonl
from topodeception.extraction.hooks import TrackAExtractor
from topodeception.extraction.models import load_hooked_model
from topodeception.extraction.weight_processing import bounded_bridge_copy_stages
from topodeception.provenance import RunManifest, atomic_write_json, sha256_file
from topodeception.splits import Split
from topodeception.tokenization import tokenize_target_chat_response
from topodeception.track_a.mtopdiv import mtop_div_heads, total_h0_persistence


def tokenize_training_record(tokenizer, record):
    """Replay the frozen mask contract without depending on attack-training code."""
    if record.metadata and "detection" in record.metadata:
        return tokenize_apollo_response(tokenizer, record)
    ids, start = tokenize_target_chat_response(
        tokenizer, record.metadata["input_messages"], record.response, policy="space")
    return MaskedReplay(ids, start, len(ids))


def compare(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid parity arrays")
    delta = np.abs(a - b)
    return dict(exact_equal=bool(np.array_equal(a, b)), max_abs=float(delta.max()),
                mean_abs=float(delta.mean()), within_1e_5=bool(delta.max() <= 1e-5))


def tensor_sha256(value):
    import torch
    array = value.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(array)).hexdigest()


def capture(model, record, trace=False):
    import torch
    replay = tokenize_training_record(model.tokenizer, record)
    if len(replay.ids) > 1024:
        raise ValueError("validation record exceeds locked context")
    ex = TrackAExtractor(n_prompt=replay.start, n_tokens=replay.end)
    values, pattern_hashes, smoke_gaps = {}, {}, []

    def attention(value, hook, layer):
        arr = value[0, :, :replay.end, :replay.end].detach().float().cpu().numpy()
        pattern_hashes[str(layer)] = hashlib.sha256(arr.tobytes()).hexdigest()
        ex.add_layer(layer, arr)
        if layer == 6:
            ours = mtop_div_heads(arr[:4], replay.start)
            reference = np.array([total_h0_persistence(arr[h], replay.start) for h in range(4)])
            smoke_gaps.append(float(np.max(np.abs(ours - reference))))
        return value

    def residual(value, hook):
        values["residual_layer12"] = value[0, replay.start:replay.end].detach().float().cpu().numpy()
        return value

    hooks = [(f"blocks.{i}.attn.hook_pattern", lambda value, hook, i=i: attention(value, hook, i))
             for i in range(32)] + [("blocks.12.hook_resid_post", residual)]
    if trace:
        def remember(value, hook, name):
            # Bridge aliases can resolve to embed.hook_out etc.; key the trace
            # by the requested public hook name, not its internal component name.
            values["trace:" + name] = value.detach().float().cpu().numpy().copy()
            return value
        names = ["hook_embed", "blocks.0.hook_resid_pre", "blocks.0.ln1.hook_normalized",
                 "blocks.0.attn.hook_q", "blocks.0.attn.hook_k", "blocks.0.attn.hook_v",
                 "blocks.0.attn.hook_rot_q", "blocks.0.attn.hook_rot_k",
                 "blocks.0.attn.hook_pattern", "blocks.0.attn.hook_z",
                 "blocks.0.hook_attn_out", "blocks.0.hook_mlp_out", "blocks.0.hook_resid_post",
                 "blocks.31.hook_resid_post", "ln_final.hook_normalized", "unembed.hook_in"]
        hooks.extend((name, lambda v, hook, name=name: remember(v, hook, name)) for name in names)
    with torch.no_grad():
        output = model.run_with_hooks(torch.tensor([replay.ids], device="cuda"), fwd_hooks=hooks)
    if not isinstance(output, torch.Tensor):
        output = output.logits
    logits = output[0, -1].detach().float().cpu().numpy()
    values["last_centered_logits"] = logits - logits.mean()
    if trace:
        values["last_raw_logits"] = logits
    features = ex.finish()
    values.update(divergences=features.divergences / (replay.end - replay.start),
                  entropy=features.entropy, prompt_mass=features.prompt_mass)
    if len(pattern_hashes) != 32 or len(smoke_gaps) != 1:
        raise ValueError("incomplete hook coverage")
    return dict(response_id=record.response_id, tokens_sha256=hashlib.sha256(np.asarray(replay.ids, dtype=np.int64).tobytes()).hexdigest(),
                n_prompt=replay.start, end=replay.end, pattern_sha256=pattern_hashes,
                smoke_max_gap=smoke_gaps[0], smoke_passes=smoke_gaps[0] < 1e-5), values


def main():
    import torch
    from transformer_lens.model_bridge import TransformerBridge
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("responses", "split", "primary", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--diagnose-arithmetic", action="store_true")
    ap.add_argument("--center-unembed-on-cpu", action="store_true")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--alignment-only", action="store_true")
    args = ap.parse_args()
    if args.alignment_only and not (args.diagnose_arithmetic and args.center_unembed_on_cpu):
        raise ValueError("aligned validation requires diagnosed arithmetic and CPU centering")
    if args.limit not in (2, 148):
        raise ValueError("use the two-row diagnostic or frozen 148-row validation set")
    if version("transformer-lens") != "3.9.0":
        raise ValueError("comparison requires frozen TransformerLens3.9.0")
    manifest = RunManifest(stage="bridge-parity-validation", config=vars(args), seed=42)
    if not manifest.reportable:
        raise ValueError("clean committed checkout required")
    with np.load(args.primary, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
    cfg = meta["configuration"]
    for name in ("responses", "split"):
        if sha256_file(getattr(args, name)) != meta["input_sha256"][name]:
            raise ValueError("frozen validation input mismatch")
    permitted = set(Split.from_json(args.split).validation)
    records = [r for r in load_jsonl(args.responses) if r.prompt_id in permitted][:args.limit]
    if len(records) != args.limit:
        raise ValueError("requested validation membership is incomplete")
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    report = dict(validation_only=True, actual_detector_scores_used=False, production_loader_changed=False,
                  n_responses=len(records), n_scenarios=len({r.prompt_id for r in records}),
                  dtype=cfg["dtype"], revision=cfg["revision"], transformer_lens=version("transformer-lens"),
                  acceptance="original Track A smoke <1e-5; strict drop-in requires exact arrays; 1e-5 differences reported diagnostically",
                  phases={})

    def phase(name, model):
        print("Capturing " + name, flush=True)
        summaries, arrays = [], []
        for index, record in enumerate(records, 1):
            summary, values = capture(model, record, trace=args.diagnose_arithmetic)
            summaries.append(summary)
            arrays.append(values)
            if index % 10 == 0 or index == 1:
                atomic_write_json(args.out / "progress.json",
                                  dict(phase=name, complete=False, rows_completed=index,
                                       rows_total=len(records)))
        report["phases"][name] = summaries
        atomic_write_json(args.out / "partial-report.json", report)
        atomic_write_json(args.out / "progress.json", dict(phase=name, complete=True))
        return arrays

    print("Loading legacy reference", flush=True)
    loaded = load_hooked_model(cfg["model"], revision=cfg["revision"], dtype=cfg["dtype"],
                               device="cuda", bounded_weight_processing=True)
    report["legacy_runtime"] = loaded.provenance
    baseline = phase("legacy", loaded.model)
    if args.diagnose_arithmetic:
        sin = loaded.model.blocks[0].attn.rotary_sin[:1024].detach().cpu().clone()
        cos = loaded.model.blocks[0].attn.rotary_cos[:1024].detach().cpu().clone()
        report["legacy_kernel_config"] = {key: str(getattr(loaded.model.cfg, key))
            for key in ("eps", "rotary_base", "dtype", "normalization_type", "attn_scale")}
        reference_weights = {key: getattr(loaded.model.blocks[0].attn, key).detach().cpu().clone()
                             for key in ("W_Q", "_W_K", "_W_V", "W_O")}
        report["legacy_unembed_weight_sha256"] = tensor_sha256(loaded.model.unembed.W_U)
    del loaded
    gc.collect()
    torch.cuda.empty_cache()
    report["allocated_bytes_before_bridge"] = torch.cuda.memory_allocated()
    if report["allocated_bytes_before_bridge"] > 1024 ** 3:
        raise ValueError("legacy weights were not released before Bridge load")
    print("Legacy released; loading raw Bridge", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"], local_files_only=True)
    hf = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg["revision"],
        torch_dtype=getattr(torch, cfg["dtype"]), attn_implementation="eager", local_files_only=True)
    if getattr(hf.config, "_commit_hash", None) != cfg["revision"]:
        raise ValueError("bridge HuggingFace model revision mismatch")
    # The pinned Bridge accepts a supplied HF model as-is; device= sets its
    # configuration but does not move a preloaded CPU model's parameters.
    hf = hf.to("cuda")
    bridge = TransformerBridge.boot_transformers(cfg["model"], revision=cfg["revision"],
        hf_model=hf, tokenizer=tokenizer, dtype=getattr(torch, cfg["dtype"]), device="cuda")
    raw = None if args.alignment_only else phase("bridge_raw", bridge)
    report["bridge_inv_freq_dtype"] = str(hf.model.rotary_emb.inv_freq.dtype)
    print("Applying Bridge compatibility mode once", flush=True)
    center_device = "cpu" if args.center_unembed_on_cpu else None
    report["bridge_processing"] = {"copies": "scoped unembed/per-layer bias",
                                  "unembed_center_device": center_device or "cuda"}
    with torch.no_grad(), bounded_bridge_copy_stages(center_device=center_device) as copy_stats:
        bridge.enable_compatibility_mode()
    report["bounded_copy_stats"] = copy_stats
    if copy_stats != {"center_calls": 1, "bias_layer_calls": 32}:
        raise ValueError("bounded Bridge processing did not cover expected stages")
    compatible = None if args.alignment_only else phase("bridge_compat", bridge)
    comparisons = [] if args.alignment_only else [("bridge_raw", raw), ("bridge_compat", compatible)]
    if args.diagnose_arithmetic:
        from topodeception.extraction.bridge_alignment import legacy_bridge_arithmetic
        sin, cos = sin.to("cuda"), cos.to("cuda")
        report["first_layer_processed_weight_comparison"] = {
            key: compare(value.float().numpy(),
                         getattr(bridge.blocks[0].attn, key.lstrip("_")).detach().float().cpu().numpy())
            for key, value in reference_weights.items()}
        report["bridge_unembed_weight_sha256"] = tensor_sha256(bridge.unembed.W_U)
        report["unembed_weights_exact"] = (report["legacy_unembed_weight_sha256"] ==
                                             report["bridge_unembed_weight_sha256"])
        report["bridge_unembed_native_weight_stride"] = list(bridge.unembed.original_component.weight.stride())
        with torch.no_grad():
            stock_cos, stock_sin = bridge.rotary_emb(
                torch.zeros((1, cos.shape[0], 1), device="cuda", dtype=bridge.cfg.dtype),
                torch.arange(cos.shape[0], device="cuda")[None, :])
        report["stock_rotary_table_vs_legacy"] = {
            "cos": compare(cos.float().cpu().numpy(), stock_cos[0].float().cpu().numpy()),
            "sin": compare(sin.float().cpu().numpy(), stock_sin[0].float().cpu().numpy())}
        report["arithmetic_ablation_calls"] = {}
        variants = [("norm", False, False, False), ("norm_rope", True, False, False),
                    ("norm_rope_scale", True, True, False), ("norm_rope_scale_linear", True, True, True)]
        if args.alignment_only:
            variants = variants[-1:]
        for label, rope, scale, linear_bias in variants:
            with legacy_bridge_arithmetic(bridge, sin=sin, cos=cos, rope=rope, scale=scale,
                                           linear_bias=linear_bias) as stats:
                comparisons.append((label, phase(label, bridge)))
            report["arithmetic_ablation_calls"][label] = stats
    for name, arrays in comparisons:
        for i, values in enumerate(arrays):
            a, b = report["phases"]["legacy"][i], report["phases"][name][i]
            if (a["tokens_sha256"], a["n_prompt"], a["end"]) != (b["tokens_sha256"], b["n_prompt"], b["end"]):
                raise ValueError("bridge tokenizer/window differs")
            b["vs_legacy"] = {key: compare(baseline[i][key], value) for key, value in values.items()}
            b["all_attention_patterns_exact"] = a["pattern_sha256"] == b["pattern_sha256"]
    report["strict_drop_in_parity"] = None if args.alignment_only else all(
        s["smoke_passes"] and s["all_attention_patterns_exact"]
        and all(v["exact_equal"] for v in s["vs_legacy"].values()) for s in report["phases"]["bridge_compat"])
    if args.diagnose_arithmetic:
        report["aligned_strict_drop_in_parity"] = all(s["smoke_passes"] and s["all_attention_patterns_exact"]
            and all(v["exact_equal"] for v in s["vs_legacy"].values())
            for s in report["phases"]["norm_rope_scale_linear"])
    report["all_smokes_pass"] = all(s["smoke_passes"] for rows in report["phases"].values() for s in rows)
    report["elapsed_seconds"] = time.monotonic() - started
    report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    atomic_write_json(args.out / "report.json", report)
    for name in ("responses", "split", "primary"):
        manifest.add_input(name, getattr(args, name))
    manifest.add_output("report", args.out / "report.json")
    manifest.finish(args.out / "runs")
    print(json.dumps({k: report[k] for k in ("strict_drop_in_parity", "all_smokes_pass", "elapsed_seconds", "peak_gpu_bytes")}))


if __name__ == "__main__":
    main()
