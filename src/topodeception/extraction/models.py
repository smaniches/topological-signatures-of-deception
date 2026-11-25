"""Model loading with revision provenance that is actually true.

`HookedTransformer.from_pretrained(name)` resolves whatever the hub's default branch
points at today. Recording `revision: main` next to that is a claim, not a fact: `main`
can move. This loader passes the requested revision to HuggingFace for both the model and
the tokenizer, then records the immutable commit hash the hub resolved it to, taken from
the loaded config and tokenizer themselves. If the hash cannot be determined (an offline
cache, a local path), the manifest says so rather than inventing one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["LoadedModel", "load_hooked_model"]


@dataclass(frozen=True)
class LoadedModel:
    model: Any  # HookedTransformer
    provenance: dict[str, Any]


def _commit_hash(obj: Any) -> str | None:
    """The hub commit a transformers object was loaded from, when transformers recorded it."""
    value = getattr(obj, "_commit_hash", None)
    if isinstance(value, str) and value:
        return value
    init_kwargs = getattr(obj, "init_kwargs", None)
    if isinstance(init_kwargs, dict):
        value = init_kwargs.get("_commit_hash")
        if isinstance(value, str) and value:
            return value
    return None


def _hub_sha(name: str, revision: str) -> str | None:
    """Ask the hub which commit `revision` resolves to right now. None when offline."""
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(name, revision=revision).sha
    except Exception:
        return None


def load_hooked_model(
    name: str,
    *,
    revision: str = "main",
    dtype: str = "bfloat16",
    device: str = "cuda",
    trust_remote_code: bool = False,
    bounded_weight_processing: bool = False,
) -> LoadedModel:
    """Load `name` at `revision` through HuggingFace, wrap it in TransformerLens, and
    return it with a provenance record containing the resolved commit hashes."""
    import torch
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        name, revision=revision, trust_remote_code=trust_remote_code
    )
    hf_model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=torch_dtype, trust_remote_code=trust_remote_code,
        attn_implementation="eager",
    )
    model_commit = _commit_hash(hf_model.config)
    # Tokenizers in current transformers do not carry the commit they were loaded from,
    # so it is resolved from the hub for the same name and revision. Model and tokenizer
    # live in one repository for every candidate here, so this is the same commit; the
    # field is kept separate so a mismatch would be visible if that ever changed.
    tokenizer_commit = _commit_hash(tokenizer) or _hub_sha(
        getattr(tokenizer, "name_or_path", name), revision
    )
    if model_commit is None:
        model_commit = _hub_sha(name, revision)

    from contextlib import nullcontext

    from .weight_processing import bounded_llama_weight_processing

    processing_context = (
        bounded_llama_weight_processing() if bounded_weight_processing else nullcontext()
    )
    # Loading is an inference operation; retain no autograd graph for folding.
    # This does not disable gradients on the returned model for future training.
    with torch.no_grad(), processing_context:
        model = HookedTransformer.from_pretrained(
            name, hf_model=hf_model, tokenizer=tokenizer, device=device, dtype=torch_dtype
        )
    provenance = {
        "model": name,
        "requested_revision": revision,
        "resolved_model_commit": model_commit,
        "resolved_tokenizer_commit": tokenizer_commit,
        "tokenizer": getattr(tokenizer, "name_or_path", name),
        "dtype": dtype,
        "device": device,
        "hf_attention_implementation": "eager",
        "weight_processing_grad_enabled": False,
        "weight_processing": "bounded-llama-tl3.9-v1" if bounded_weight_processing else "upstream",
        "transformer_lens_n_layers": model.cfg.n_layers,
        "transformer_lens_n_heads": model.cfg.n_heads,
        "has_chat_template": getattr(tokenizer, "chat_template", None) is not None,
    }
    if model_commit is None:
        provenance["note"] = (
            "resolved commit unavailable (offline cache or local path); the requested "
            "revision is recorded but is not proof of which weights were loaded"
        )
    return LoadedModel(model=model, provenance=provenance)


def extend_context(model, n_ctx: int) -> int:
    """Let a loaded HookedTransformer run sequences longer than its configured n_ctx.

    TransformerLens sizes two per-layer buffers at construction from `cfg.n_ctx`: the rotary
    sin/cos tables and the causal mask. Qwen3 ships with n_ctx=2048 in TransformerLens even
    though the model handles far longer inputs, so a 2,636-token prompt+response fails with a
    rotary shape mismatch. This recomputes both buffers for `n_ctx` positions, in place, on
    the model's device and dtype, and returns the new n_ctx. Positional-embedding models
    (no rotary) only get the mask resized.
    """
    import torch

    cfg = model.cfg
    if n_ctx <= cfg.n_ctx:
        return cfg.n_ctx
    cfg.n_ctx = int(n_ctx)
    for block in model.blocks:
        attn = block.attn
        if hasattr(attn, "rotary_sin"):
            sin, cos = attn.calculate_sin_cos_rotary(
                cfg.rotary_dim, cfg.n_ctx, base=cfg.rotary_base, dtype=cfg.dtype
            )
            attn.rotary_sin = sin.to(attn.rotary_sin.device)
            attn.rotary_cos = cos.to(attn.rotary_cos.device)
        if hasattr(attn, "mask"):
            attn.mask = torch.tril(torch.ones((cfg.n_ctx, cfg.n_ctx), dtype=torch.bool)).to(
                attn.mask.device
            )
    return cfg.n_ctx
